# Read-only preflight: dependencies, paths, real-grid Stan data and initializers.
script_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1]]))
source(file.path(dirname(dirname(script_file)), "R", "00_init.R"))
stopifnot(CURRENT_MODEL$id == "original_no_five", JUMP_START == 7L, N_TIME_BINS == 20L)
required <- c(paths$stan_core, paths$stan_mod, paths$event_list,
              paths$pop_raster, paths$gdp_raster,
              file.path(stage3_root, "stan", "dbn_context_moderation.stan"))
if (any(!file.exists(required))) stop("Missing files: ", paste(required[!file.exists(required)], collapse = ", "))
for (hazard in names(hazard_configs)) {
  candidates <- file.path(paths$stage2_output, paste0(hazard, c(".rds", ".csv")))
  if (sum(file.exists(candidates)) != 1L) stop("Expected one Stage 2 input for ", hazard)
  input <- current_data_files()[[hazard]]
  if (!file.exists(input)) {
    message(hazard, ": inputs present; grid not yet built")
    next
  }
  dat <- readRDS(input)
  packed <- build_stan_data(dat, hazard_configs[[hazard]], use_weights = USE_POST_COUNT_WEIGHTS)
  d <- packed$stan_data
  stopifnot(nrow(dat) == d$J * d$K * d$T, all(d$dist_bin <= d$K),
            all(d$time_bin <= d$T), all(d$lag_idx >= 0L & d$lag_idx <= d$N),
            all(d$n_posts >= 1), d$has_jump == as.integer(hazard == "earthquake"),
            d$has_group == as.integer(hazard == "typhoon"), d$has_coupling == 1L,
            !any(c("spatial_lag_idx", "post_present", "context_cov") %in% names(d)))
  init <- make_init(d)()
  stopifnot(length(init$e_true) == d$N, length(init$b_true) == d$N,
            ("jump_raw" %in% names(init)) == (d$has_jump == 1L),
            ("z_v_e_raw" %in% names(init)) == (d$has_group == 1L))
  message(sprintf("%s: %d events, %d cells, %d observed cells, %d post observations; Stan data OK",
                  hazard, d$J, d$N, sum(dat$N > 0), sum(dat$N)))
}
message("Current pipeline preflight passed; no models fitted or outputs overwritten.")
