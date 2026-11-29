# Sensitivity: refit the earthquake baseline with the jump term switched off
# (has_jump = 0), same grid, same settings as the current fit, to measure what
# the no-jump temporal marginal actually looks like (trough depth/width)
# instead of quoting the hand-wavy estimate.
#
# Usage: Rscript sensitivity_nojump_earthquake.R

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) != 1) stop("run this file with Rscript")
script_file <- normalizePath(sub("^--file=", "", script_arg))
stage3_dir <- dirname(dirname(script_file))
source(file.path(stage3_dir, "R", "00_init.R"))


# counterfactual model: identical earthquake grid, no jump term
hazard_configs$earthquake$has_jump <- 0
dat <- readRDS(current_data_files()[["earthquake"]])
out_dir <- file.path(stage3_dir, "output", "sensitivity_nojump")
result <- fit_hazard(hazard = "earthquake", variant = "baseline",
                     use_weights = 1, dat = dat,
                     settings = fit_settings, output_dir = out_dir,
                     quick = FALSE)

source(file.path(stage3_dir, "R", "figures.R"))
tt0 <- temporal_trajectory(result$draws, hazard_configs$earthquake)
curve0 <- colMeans(tt0$prob_b)
hours <- tt0$time_hour

dr1 <- readRDS(file.path(stage3_dir, "output", "current", "earthquake",
                         "earthquake_baseline_w1_draws.rds"))
cfg1 <- hazard_configs$earthquake
cfg1$has_jump <- 1
tt1 <- temporal_trajectory(dr1, cfg1)
curve1 <- colMeans(tt1$prob_b)

pre <- mean(curve0[hours < 0])
trough <- which.min(curve0)
below <- hours[curve0 < pre]
cat(sprintf("no-jump B marginal: pre-event mean %.3f\n", pre))
cat(sprintf("  trough %.3f at %+g h (with-jump: %.3f at %+g h)\n",
            curve0[trough], hours[trough], min(curve1), hours[which.min(curve1)]))
cat(sprintf("  bins below pre-event level: %+g h .. %+g h\n",
            min(below), max(below)))
cat("curve0:", sprintf("%.3f", curve0), "\n")
write.csv(data.frame(hours = hours, no_jump = curve0, with_jump = curve1),
          file.path(out_dir, "earthquake_B_temporal_nojump_vs_with.csv"),
          row.names = FALSE)
cat("saved:", file.path(out_dir, "earthquake_B_temporal_nojump_vs_with.csv"), "\n")
