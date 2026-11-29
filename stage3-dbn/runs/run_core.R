# Fit the four current baselines from the canonical aggregated grids.
script_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1]]))
source(file.path(dirname(dirname(script_file)), "R", "00_init.R"))
hazards <- commandArgs(trailingOnly = TRUE)
if (length(hazards) == 0L) hazards <- names(hazard_configs)
if (any(!hazards %in% names(hazard_configs))) stop("Unknown hazard requested")
for (hazard in hazards) {
  input <- current_data_files()[[hazard]]
  if (!file.exists(input)) stop("Run build_spatiotemporal_data.R first: ", input)
  output <- file.path(paths$out_dir, hazard)
  dat <- readRDS(input)
  result <- fit_hazard(hazard, variant = "baseline", use_weights = USE_POST_COUNT_WEIGHTS,
                       dat = dat, settings = fit_settings, output_dir = output)
  summary <- summarize_draws(result$draws, hazard, "baseline_w1")
  write_summary(summary, file.path(output, paste0(hazard, "_current_parameter_summary.csv")))
  jsonlite::write_json(list(
    model = CURRENT_MODEL$id, source_md5 = as.list(tools::md5sum(c(paths$stan_core, paths$current_model))),
    input_grid = normalizePath(input), cells = nrow(dat), events = dplyr::n_distinct(dat$event_id),
    observed_cells = sum(dat$N > 0), post_observations = sum(dat$N),
    use_post_count_weights = USE_POST_COUNT_WEIGHTS, inference = fit_settings
  ), file.path(output, "manifest.json"), pretty = TRUE, auto_unbox = TRUE)
}
