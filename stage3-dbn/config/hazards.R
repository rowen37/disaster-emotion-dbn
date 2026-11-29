# =====================================================================
# Stage 3 - DBN pipeline: single source of truth for hazard configs,
# fitting settings and paths. No magic numbers elsewhere.
# =====================================================================

TIME_MIN   <- -72   # hours before the event
TIME_MAX   <- 168   # hours after the event
BIN_HOURS  <- 12    # time-bin width
N_TIME_BINS <- (TIME_MAX - TIME_MIN) %/% BIN_HOURS   # 20

# Locked Stage 2 -> Stage 3 interface for the current analysis. All four
# hazards must use the same uncalibrated model score. Switching to calibrated
# probabilities later must be an explicit, all-hazard configuration change;
# there is no automatic fallback or per-file choice.
BEHAVIOR_PROBABILITY_MODE <- "raw"
BEHAVIOR_PROBABILITY_COLUMN <- "behavior_prob"

# Main-model observation weighting: 1 makes each cell's observation precision
# depend on its post count N, shared by the emotion and behavior channels.
USE_POST_COUNT_WEIGHTS <- 1L

# Index of the first post-event time bin: time_gap = 0 falls in bin
# (0 - TIME_MIN)/BIN_HOURS + 1. A hard-coded `t >= 8` would activate
# the jump one bin too late.
JUMP_START <- (0 - TIME_MIN) %/% BIN_HOURS + 1          # = 7, i.e. the [0, +12h) bin
stopifnot(JUMP_START == 7)

hazard_configs <- list(
  earthquake = list(
    label = "earthquake", K = 10, ring_km = 5, max_dist_km = 50,
    df_dist = 6, df_time = 8, has_jump = 1,
    ev_covs = c("mag", "depth")
  ),
  landslide = list(
    label = "landslide", K = 10, ring_km = 5, max_dist_km = 50,
    df_dist = 6, df_time = 8, has_jump = 0,
    ev_covs = c("rain72h_max")
  ),
  debris_flow = list(
    label = "debris_flow", K = 10, ring_km = 5, max_dist_km = 50,
    df_dist = 6, df_time = 8, has_jump = 0,
    ev_covs = c("imax_1h")
  ),
  typhoon = list(
    label = "typhoon", K = 20, ring_km = 10, max_dist_km = 200,
    df_dist = 5, df_time = 8, has_jump = 0,
    ev_covs = c("typhoon_level"),
    group_col = "typhoon_id"   # nesting: track points (events) nested in typhoons (groups)
  )
)

# Final fitting settings: tol_rel_obj = 0.01 (ELBO relative improvement
# < 1% plateau criterion), iteration cap 30000 (most fits had not reached
# the 0.01 plateau at 20k).
fit_settings <- list(
  iter          = 30000,
  grad_samples  = 5,
  elbo_samples  = 200,
  output_samples = 1000,
  eta           = 0.1,
  tol_rel_obj   = 0.01,
  seed          = 123
)

# Repository-local paths; optional overrides are explicit.
repo_root <- normalizePath(file.path(stage3_root, ".."), mustWork = FALSE)
paths <- list(
  stage1_output = file.path(repo_root, "data"),
  stage2_input = file.path(repo_root, "data"),
  stage2_output = Sys.getenv("STAGE2_OUTPUT_DIR", file.path(repo_root, "data_stage2")),
  stage3_data = file.path(stage3_root, "data"),
  legacy_rds = file.path(stage3_root, "data"),
  event_list = file.path(repo_root, "data", "eventlist.csv"),
  event_feat = file.path(repo_root, "data", "eventlist.csv"),
  pop_raster = Sys.getenv("POP_RASTER", file.path(repo_root, "data", "chn_pd_2020_1km.tif")),
  gdp_raster = Sys.getenv("GDP_RASTER", file.path(repo_root, "data", "gdp2020.tif")),
  stan_core = file.path(stage3_root, "stan", "dbn_core.stan"),
  stan_mod = file.path(stage3_root, "stan", "dbn_moderator.stan"),
  out_dir = file.path(stage3_root, "output", "current"),
  current_model = file.path(stage3_root, "model.json"),
  fig_dir = file.path(stage3_root, "output", "current", "four_hazard", "figs")
)
current_draw_files <- function() {
  h <- names(hazard_configs)
  setNames(file.path(paths$out_dir, h, paste0(h, "_baseline_w1_draws.rds")), h)
}
current_data_files <- function() {
  h <- names(hazard_configs)
  setNames(file.path(paths$stage3_data, paste0(h, "_st_data.rds")), h)
}

# Ring centers: seq(ring_km/2, max - ring_km/2, length.out = K)
# K=10, 5-km rings -> 2.5, 7.5, ..., 47.5; K=20, 10-km rings -> 5, 15, ..., 195
ring_centers <- function(cfg) {
  seq(cfg$ring_km / 2, cfg$max_dist_km - cfg$ring_km / 2, length.out = cfg$K)
}

time_bin_centers <- function() {
  TIME_MIN + (seq_len(N_TIME_BINS) - 0.5) * BIN_HOURS   # -66, -54, ..., 162
}
