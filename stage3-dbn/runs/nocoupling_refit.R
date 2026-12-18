# =====================================================================
# 无耦合对照重新拟合（导师要求）：has_coupling = 0，θ₁/θ₂ 不存在于拟合。
#
# 与 theta 敏感性分析（sensitivity_theta_current.R，固定后验的置零扰动，
# 不是重新拟合）相对照：
#   1) 四灾种用与基线完全相同的数据、设置与种子重新拟合，仅去掉耦合项；
#   2) B-space/B-time 用与敏感性分析相同的潜状态均值法计算 RMSE，
#      E-space/E-time 用与 evaluate_current_posterior_predictive.R 相同的
#      完整观测模型复制法计算 RMSE（与敏感性表 E 负对照列同方法）；
#   3) 与置零扰动结果（theta_sensitivity_rmse.csv 的 baseline 与 both_zero
#      行）按 hazard 汇成 6 字段对比表：置零扰动与重新拟合两种方法各
#      原 RMSE、去耦合后 RMSE、变化百分比三列，每灾种一行，写入
#      仓库根目录 revised/。
#
# 用法:
#   Rscript stage3-dbn/runs/nocoupling_refit.R              # 全部灾种
#   Rscript stage3-dbn/runs/nocoupling_refit.R typhoon      # 指定灾种
#   Rscript stage3-dbn/runs/nocoupling_refit.R --join-only  # 跳过拟合与指标
# =====================================================================
script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) != 1) stop("run this file with Rscript")
script_file <- normalizePath(sub("^--file=", "", script_arg))
stage3_dir <- dirname(dirname(script_file))
source(file.path(stage3_dir, "R", "00_init.R"))

if (!identical(CURRENT_MODEL$id, "original_no_five")) {
  stop("model.json is not original_no_five: ", CURRENT_MODEL$id)
}

args <- commandArgs(trailingOnly = TRUE)
join_only <- "--join-only" %in% args
hazards <- setdiff(args, "--join-only")
if (length(hazards) == 0L) hazards <- names(hazard_configs)
if (any(!hazards %in% names(hazard_configs))) stop("Unknown hazard requested")

hazard_cn <- c(
  earthquake = "地震", typhoon = "台风",
  landslide = "滑坡", debris_flow = "泥石流"
)

out_dir <- file.path(stage3_dir, "output", "nocoupling_refit")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
refit_draw_file <- function(hazard) {
  # 与 fit_hazard 的存档名一致：cfg2 追加 "_nocoupling"
  file.path(out_dir, paste0(hazard, "_baseline_nocoupling_w1_draws.rds"))
}

metrics_file <- file.path(out_dir, "nocoupling_refit_metrics.csv")
curves_file <- file.path(out_dir, "nocoupling_refit_marginal_curves.csv")
report_file <- file.path(out_dir, "nocoupling_refit_report.txt")
theta_file <- file.path(
  stage3_dir, "output", "current", "four_hazard", "theta_sensitivity",
  "theta_sensitivity_rmse.csv"
)
table_file <- file.path(
  repo_root, "revised",
  "nocoupling_refit_vs_theta_zero.csv"
)

# ---------------------------------------------------------------------
# 阶段 1：无耦合重新拟合（与基线唯一差异 = has_coupling = 0）
# ---------------------------------------------------------------------
if (!join_only) {
  for (hazard in hazards) {
    target <- refit_draw_file(hazard)
    if (file.exists(target)) {
      message("[", hazard, "] no-coupling draws already exist, skip fit")
      next
    }
    input <- current_data_files()[[hazard]]
    if (!file.exists(input)) stop("Run build_spatiotemporal_data.R first: ", input)
    message("[", hazard, "] no-coupling refit (has_coupling = 0)")
    hazard_configs[[hazard]]$has_coupling <- 0L
    dat <- readRDS(input)
    result <- fit_hazard(hazard, variant = "baseline",
                         use_weights = USE_POST_COUNT_WEIGHTS,
                         dat = dat, settings = fit_settings, output_dir = out_dir)
    stopifnot(file.exists(target))

    # theta1/theta2 在 has_coupling=0 时是恒为 0 的 transformed 参数，不属于结果
    summary <- summarize_draws(result$draws, hazard, "baseline_nocoupling_w1")
    summary <- summary[!summary$parameter %in% c("theta1", "theta2"), ]
    write_summary(summary, file.path(out_dir, paste0(hazard, "_nocoupling_parameter_summary.csv")))

    jsonlite::write_json(list(
      model = CURRENT_MODEL$id,
      has_coupling = 0L,
      source_md5 = as.list(tools::md5sum(c(paths$stan_core, paths$current_model))),
      input_grid = normalizePath(input), cells = nrow(dat),
      events = dplyr::n_distinct(dat$event_id),
      observed_cells = sum(dat$N > 0), post_observations = sum(dat$N),
      use_post_count_weights = USE_POST_COUNT_WEIGHTS, inference = fit_settings
    ), file.path(out_dir, paste0(hazard, "_manifest.json")), pretty = TRUE, auto_unbox = TRUE)

    rm(dat, result, summary)
    invisible(gc())
  }
}

# ---------------------------------------------------------------------
# 阶段 2：四曲线 RMSE（方法分别对齐敏感性分析与后验预测评估）
# ---------------------------------------------------------------------
ordered_state_columns <- function(draws, state) {
  pattern <- paste0("^", state, "\\[[0-9]+\\]$")
  columns <- grep(pattern, names(draws), value = TRUE)
  indices <- as.integer(sub(paste0("^", state, "\\[([0-9]+)\\]$"), "\\1", columns))
  columns[order(indices)]
}

mean_by_level <- function(values, groups, levels) {
  vapply(levels, function(level) mean(values[groups == level]), numeric(1))
}

# 潜状态均值法：与 sensitivity_theta_current.R 的 B 曲线完全一致
latent_b_marginals <- function(dat, draws, b_columns, chunk_size = 400L) {
  observed_idx <- which(!is.na(dat$B_obs))
  time_levels <- sort(unique(dat$time_bin[observed_idx]))
  space_levels <- sort(unique(dat$dist_bin[observed_idx]))
  time_count <- tabulate(match(dat$time_bin[observed_idx], time_levels), nbins = length(time_levels))
  space_count <- tabulate(match(dat$dist_bin[observed_idx], space_levels), nbins = length(space_levels))
  time_sum <- numeric(length(time_levels))
  space_sum <- numeric(length(space_levels))
  for (cells in split(observed_idx, ceiling(seq_along(observed_idx) / chunk_size))) {
    state <- suppressWarnings(as.matrix(draws[, b_columns[cells], drop = FALSE]))
    pred <- colMeans(stats::plogis(state))
    ti <- match(dat$time_bin[cells], time_levels)
    si <- match(dat$dist_bin[cells], space_levels)
    for (g in unique(ti)) time_sum[g] <- time_sum[g] + sum(pred[ti == g])
    for (g in unique(si)) space_sum[g] <- space_sum[g] + sum(pred[si == g])
  }
  list(
    levels = list(time = time_levels, space = space_levels),
    centers = list(
      time = mean_by_level(dat$time_center_hour[observed_idx], dat$time_bin[observed_idx], time_levels),
      space = mean_by_level(dat$dist_center_km[observed_idx], dat$dist_bin[observed_idx], space_levels)
    ),
    observed = list(
      time = mean_by_level(dat$B_obs[observed_idx], dat$time_bin[observed_idx], time_levels),
      space = mean_by_level(dat$B_obs[observed_idx], dat$dist_bin[observed_idx], space_levels)
    ),
    predicted = list(time = time_sum / time_count, space = space_sum / space_count)
  )
}

# 完整观测模型复制法：与 evaluate_current_posterior_predictive.R 的 E 通道一致
replicated_e_marginals <- function(dat, draws, e_columns, chunk_size = 400L) {
  observed_idx <- which(!is.na(dat$E_obs))
  time_levels <- sort(unique(dat$time_bin[observed_idx]))
  space_levels <- sort(unique(dat$dist_bin[observed_idx]))
  time_count <- tabulate(match(dat$time_bin[observed_idx], time_levels), nbins = length(time_levels))
  space_count <- tabulate(match(dat$dist_bin[observed_idx], space_levels), nbins = length(space_levels))
  n_draws <- nrow(draws)
  time_sums <- matrix(0, nrow = n_draws, ncol = length(time_levels))
  space_sums <- matrix(0, nrow = n_draws, ncol = length(space_levels))
  sigma <- as.numeric(draws$sigma_obs_e)
  for (cells in split(observed_idx, ceiling(seq_along(observed_idx) / chunk_size))) {
    state <- suppressWarnings(as.matrix(draws[, e_columns[cells], drop = FALSE]))
    counts <- pmax(as.numeric(dat$N[cells]), 1)
    sd_matrix <- outer(sigma, 1 / sqrt(counts))
    replicated <- matrix(
      stats::rnorm(length(state), mean = as.vector(state), sd = as.vector(sd_matrix)),
      nrow = n_draws, ncol = length(cells)
    )
    replicated <- stats::plogis(replicated)
    ti <- match(dat$time_bin[cells], time_levels)
    si <- match(dat$dist_bin[cells], space_levels)
    for (g in unique(ti)) time_sums[, g] <- time_sums[, g] + rowSums(replicated[, ti == g, drop = FALSE])
    for (g in unique(si)) space_sums[, g] <- space_sums[, g] + rowSums(replicated[, si == g, drop = FALSE])
  }
  replicated_time <- sweep(time_sums, 2, time_count, "/")
  replicated_space <- sweep(space_sums, 2, space_count, "/")
  list(
    levels = list(time = time_levels, space = space_levels),
    centers = list(
      time = mean_by_level(dat$time_center_hour[observed_idx], dat$time_bin[observed_idx], time_levels),
      space = mean_by_level(dat$dist_center_km[observed_idx], dat$dist_bin[observed_idx], space_levels)
    ),
    observed = list(
      time = mean_by_level(dat$E_obs[observed_idx], dat$time_bin[observed_idx], time_levels),
      space = mean_by_level(dat$E_obs[observed_idx], dat$dist_bin[observed_idx], space_levels)
    ),
    predicted = list(time = colMeans(replicated_time), space = colMeans(replicated_space))
  )
}

rmse <- function(observed, predicted) sqrt(mean((observed - predicted)^2))

if (!join_only) {
  set.seed(123)   # 与 evaluate_current_posterior_predictive.R 同种子
  refit_rows <- list()
  curve_rows <- list()

  for (hazard in hazards) {
    draw_file <- refit_draw_file(hazard)
    if (!file.exists(draw_file)) {
      stop("missing no-coupling draws for ", hazard, ": run the fit phase first")
    }
    message("[", hazard, "] no-coupling marginal RMSE")
    draws <- readRDS(draw_file)
    dat <- readRDS(current_data_files()[[hazard]])
    e_columns <- ordered_state_columns(draws, "e_true")
    b_columns <- ordered_state_columns(draws, "b_true")
    if (length(e_columns) != nrow(dat) || length(b_columns) != nrow(dat)) {
      stop(hazard, " latent-state/data mismatch")
    }
    if ("theta_arr" %in% names(draws)) {
      stop(hazard, " draws contain theta_arr: these are not no-coupling draws")
    }

    e_res <- replicated_e_marginals(dat, draws, e_columns)
    b_res <- latent_b_marginals(dat, draws, b_columns)

    for (dimension in c("time", "space")) {
      curve_rows[[length(curve_rows) + 1L]] <- data.frame(
        hazard = hazard, channel = "E", dimension = dimension,
        bin = e_res$levels[[dimension]], center = e_res$centers[[dimension]],
        observed_mean = e_res$observed[[dimension]],
        predictive_mean = e_res$predicted[[dimension]],
        stringsAsFactors = FALSE
      )
      curve_rows[[length(curve_rows) + 1L]] <- data.frame(
        hazard = hazard, channel = "B", dimension = dimension,
        bin = b_res$levels[[dimension]], center = b_res$centers[[dimension]],
        observed_mean = b_res$observed[[dimension]],
        predictive_mean = b_res$predicted[[dimension]],
        stringsAsFactors = FALSE
      )
    }

    beta_e <- as.numeric(draws$beta_e)
    beta_b <- as.numeric(draws$beta_b)
    refit_rows[[hazard]] <- data.frame(
      hazard = hazard,
      nocoupling_refit_E_space = rmse(e_res$observed$space, e_res$predicted$space),
      nocoupling_refit_E_time = rmse(e_res$observed$time, e_res$predicted$time),
      nocoupling_refit_B_space = rmse(b_res$observed$space, b_res$predicted$space),
      nocoupling_refit_B_time = rmse(b_res$observed$time, b_res$predicted$time),
      nocoupling_refit_beta_e_mean = mean(beta_e),
      nocoupling_refit_beta_e_sd = stats::sd(beta_e),
      nocoupling_refit_beta_e_Q2.5 = unname(stats::quantile(beta_e, 0.025)),
      nocoupling_refit_beta_e_Q97.5 = unname(stats::quantile(beta_e, 0.975)),
      nocoupling_refit_beta_b_mean = mean(beta_b),
      nocoupling_refit_beta_b_sd = stats::sd(beta_b),
      nocoupling_refit_beta_b_Q2.5 = unname(stats::quantile(beta_b, 0.025)),
      nocoupling_refit_beta_b_Q97.5 = unname(stats::quantile(beta_b, 0.975)),
      stringsAsFactors = FALSE
    )

    rm(draws, dat, e_res, b_res)
    invisible(gc())
  }

  refit_df <- do.call(rbind, refit_rows[hazards])
  curve_df <- do.call(rbind, curve_rows)
  rownames(refit_df) <- NULL
  rownames(curve_df) <- NULL
  utils::write.csv(refit_df, metrics_file, row.names = FALSE)
  utils::write.csv(curve_df, curves_file, row.names = FALSE)
} else {
  refit_df <- utils::read.csv(metrics_file, check.names = FALSE)
  refit_df <- refit_df[refit_df$hazard %in% hazards, ]
}

# ---------------------------------------------------------------------
# 阶段 3：置零扰动 vs 无耦合重拟合 对比表（B-space 行为空间 RMSE）
#   每灾种一行；两种方法各 3 列：原 RMSE（同一耦合基线）、去耦合后
#   RMSE、相对变化百分比
# ---------------------------------------------------------------------
if (!file.exists(theta_file)) {
  stop("missing previous theta-zero perturbation results: ", theta_file)
}
theta_df <- utils::read.csv(theta_file, check.names = FALSE)
baseline_df <- theta_df[theta_df$scenario == "baseline", ]
both_zero <- theta_df[theta_df$scenario == "both_zero", ]
if (nrow(baseline_df) == 0L || nrow(both_zero) == 0L) {
  stop("theta sensitivity file lacks baseline/both_zero rows: ", theta_file)
}

compare_hazards <- intersect(names(hazard_configs), refit_df$hazard)
base_idx <- match(compare_hazards, baseline_df$hazard)
zero_idx <- match(compare_hazards, both_zero$hazard)
refit_idx <- match(compare_hazards, refit_df$hazard)
if (anyNA(base_idx) || anyNA(zero_idx) || anyNA(refit_idx)) {
  stop("hazard mismatch between theta sensitivity and no-coupling refit results")
}

table_df <- data.frame(
  hazard = compare_hazards,
  theta_zero_rmse_coupled = baseline_df$`B-space`[base_idx],
  theta_zero_rmse_nocoupling = both_zero$`B-space`[zero_idx],
  refit_rmse_coupled = baseline_df$`B-space`[base_idx],
  refit_rmse_nocoupling = refit_df$nocoupling_refit_B_space[refit_idx],
  stringsAsFactors = FALSE
)
table_df$theta_zero_pct_change <-
  100 * (table_df$theta_zero_rmse_nocoupling - table_df$theta_zero_rmse_coupled) /
  table_df$theta_zero_rmse_coupled
table_df$refit_pct_change <-
  100 * (table_df$refit_rmse_nocoupling - table_df$refit_rmse_coupled) /
  table_df$refit_rmse_coupled
table_df <- table_df[, c(
  "hazard",
  "theta_zero_rmse_coupled", "theta_zero_rmse_nocoupling", "theta_zero_pct_change",
  "refit_rmse_coupled", "refit_rmse_nocoupling", "refit_pct_change"
)]
stopifnot(
  nrow(table_df) == length(compare_hazards),
  all(is.finite(as.matrix(table_df[, -1])))
)

utils::write.csv(table_df, table_file, row.names = FALSE)
message("saved: ", table_file)

# ---------------------------------------------------------------------
# 报告：基线 vs 置零扰动 vs 无耦合重新拟合
# ---------------------------------------------------------------------
both_zero <- theta_df[theta_df$scenario == "both_zero", ]
compare <- merge(
  baseline_df[, c("hazard", "B-space", "B-time", "E-space", "E-time")],
  both_zero[, c("hazard", "B-space", "B-time")],
  by = "hazard", suffixes = c("_baseline", "_theta_zero")
)
compare <- merge(compare, refit_df, by = "hazard")
report <- c(
  "无耦合对照：置零扰动（固定后验） vs 重新拟合（has_coupling = 0）",
  paste0("模型: ", CURRENT_MODEL$id, "；种子与推断设置与基线一致"),
  "B-space/B-time 为潜状态均值法（与 theta 敏感性分析一致）；E-space/E-time 为完整观测模型复制法（负对照）。",
  "",
  paste0(
    "灾害 | B-space 基线 | B-space 置零 | B-space 重拟合 | ",
    "B-time 基线 | B-time 置零 | B-time 重拟合 | E-space 基线 | E-space 重拟合 | E-time 基线 | E-time 重拟合"
  ),
  vapply(seq_len(nrow(compare)), function(i) {
    z <- compare[i, ]
    sprintf(
      "%s | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f",
      unname(hazard_cn[z$hazard]),
      z$`B-space_baseline`, z$`B-space_theta_zero`, z$nocoupling_refit_B_space,
      z$`B-time_baseline`, z$`B-time_theta_zero`, z$nocoupling_refit_B_time,
      z$`E-space`, z$nocoupling_refit_E_space,
      z$`E-time`, z$nocoupling_refit_E_time
    )
  }, character(1))
)
writeLines(report, report_file)
cat(paste(report, collapse = "\n"), "\n")
message("saved: ", report_file)
