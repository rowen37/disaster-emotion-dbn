# One ordered Stage 3 entry point. Each phase runs in a fresh R process.
script_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1]]))
runs <- dirname(script_file)
phases <- list(
  aggregate = "build_spatiotemporal_data.R",
  fit = "run_core.R",
  context = "run_current_context_moderation.R",
  report = c("print_current_four_hazard_spatial_summary.R", "print_current_four_hazard_spatiotemporal_report.R"),
  evaluate = "evaluate_current_posterior_predictive.R",
  figures = "make_current_four_hazard_figures.R"
)
args <- commandArgs(trailingOnly = TRUE)
if ("--check" %in% args) {
  status <- system2(file.path(R.home("bin"), "Rscript"), shQuote(file.path(runs, "check_pipeline.R")))
  quit(status = status)
}
dry <- "--dry-run" %in% args
selected <- args[!args %in% c("--dry-run")]
if (length(selected) == 0L) selected <- names(phases)
if (any(!selected %in% names(phases))) stop("Phases: ", paste(names(phases), collapse = ", "))
for (phase in selected) {
  for (script in phases[[phase]]) {
    message(phase, ": Rscript ", file.path(runs, script))
    if (dry) next
    status <- system2(file.path(R.home("bin"), "Rscript"), shQuote(file.path(runs, script)))
    if (status != 0L) stop("Phase ", phase, " failed (", status, ")")
  }
}
