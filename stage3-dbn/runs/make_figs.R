# Pipeline: redraw the 16 four-hazard posterior-curve figures from figs_data/
# with unified per-channel y-axis scales (pooled over all hazards and both
# domains, snapped to a 0.05 grid) so panels are directly comparable across
# hazards. Writes PNGs with the original filenames into figs_output/.
#
# Usage: Rscript make_figs.R   (from anywhere; paths resolve via --file=)

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) != 1) stop("run this file with Rscript")
script_file <- normalizePath(sub("^--file=", "", script_arg))
stage3_dir <- dirname(dirname(script_file))
figs_dir <- file.path(stage3_dir, "output", "current", "four_hazard", "figs")

suppressPackageStartupMessages({
  library(ggplot2)
  library(readr)
})

data_dir <- file.path(figs_dir, "figs_data")
out_dir <- file.path(figs_dir, "figs_output")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

profile_files <- c(
  temporal = file.path(data_dir, "four_hazard_temporal_curve_profiles.csv"),
  spatial = file.path(data_dir, "four_hazard_spatial_curve_profiles.csv")
)
peak_files <- c(
  temporal = file.path(data_dir, "four_hazard_temporal_peak_summary.csv"),
  spatial = file.path(data_dir, "four_hazard_spatial_peak_summary.csv")
)
missing <- c(profile_files, peak_files)[!file.exists(c(profile_files, peak_files))]
if (length(missing)) stop("missing inputs: ", paste(missing, collapse = ", "))

profiles <- lapply(profile_files, readr::read_csv, show_col_types = FALSE)
peaks <- lapply(peak_files, readr::read_csv, show_col_types = FALSE)

hazards <- c("earthquake", "typhoon", "landslide", "debris_flow")
short <- c(earthquake = "eq", typhoon = "ty", landslide = "ls", debris_flow = "df")
titles <- c(
  earthquake = "Earthquake", typhoon = "Typhoon",
  landslide = "Landslide", debris_flow = "Debris flow"
)
channel_names <- c(E = "Emotion score", B = "Behavior score")
channel_colors <- c(E = "#C74343", B = "#2869A8")

# Curated late-window secondary peaks on the E temporal curves (from the
# four-hazard spatiotemporal report): eq +78 h 0.342, ls +78 h 0.301,
# ty +102 h 0.258, df +162 h 0.247 (last-window boundary; +78 h is the
# df primary). Y values are read from the curve profiles at draw time.
secondary_peaks <- data.frame(
  hazard = c("earthquake", "landslide", "typhoon", "debris_flow"),
  channel = "E", domain = "temporal",
  x = c(78, 78, 102, 162),
  stringsAsFactors = FALSE
)

# Unified y scale per channel: pool the 95% ribbon extents of all hazards in
# both domains, add breathing room, then snap outward to a 0.05 grid.
y_grid <- 0.05
y_scale <- list()
for (ch in c("E", "B")) {
  vals <- unlist(lapply(profiles, function(df)
    unlist(df[c(paste0(ch, "_Q2.5"), paste0(ch, "_Q97.5"))])
  ))
  lo <- round((floor((min(vals) - 0.01) / y_grid)) * y_grid, 2)
  hi <- round((ceiling((max(vals) + 0.01) / y_grid)) * y_grid, 2)
  y_scale[[ch]] <- c(lo, hi)
}

base_theme <- theme_classic(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 14, margin = margin(b = 4)),
    plot.subtitle = element_text(size = 10.5, color = "grey35", margin = margin(b = 8)),
    axis.title = element_text(size = 12),
    axis.text = element_text(size = 10.5, color = "grey15"),
    plot.margin = margin(12, 18, 12, 12)
  )

make_one <- function(hazard, channel, domain = c("temporal", "spatial")) {
  domain <- match.arg(domain)
  color <- unname(channel_colors[[channel]])
  limits <- y_scale[[channel]]
  dat <- profiles[[domain]][profiles[[domain]]$hazard == hazard, ]
  peak <- peaks[[domain]][
    peaks[[domain]]$hazard == hazard & peaks[[domain]]$channel == channel, ]

  plot_dat <- data.frame(
    x = if (domain == "temporal") dat$time_center_hour else dat$distance_km,
    mean = dat[[paste0(channel, "_mean")]],
    low = dat[[paste0(channel, "_Q2.5")]],
    high = dat[[paste0(channel, "_Q97.5")]]
  )
  x <- plot_dat$x

  if (domain == "temporal") {
    file <- sprintf("%s_t_%s.png", short[[hazard]], tolower(channel))
    x_label <- "Time relative to event (hours)"
    subtitle <- sprintf(
      "%s; posterior mean and 95%% interval; peak window [%+g, %+g) h",
      channel_names[[channel]], peak$peak_window_start_hour,
      peak$peak_window_end_hour
    )
    x_breaks <- sort(unique(c(seq(-72, 168, by = 48), 0)))
    peak_x <- peak$peak_time_center_hour
    peak_label <- sprintf("Peak %+g h  |  %.3f", peak_x, peak$peak_score_mean)
    ref_line <- geom_vline(xintercept = 0, linetype = "dashed",
                           color = "grey55", linewidth = 0.45)
  } else {
    file <- sprintf("%s_s_%s.png", short[[hazard]], tolower(channel))
    x_label <- "Distance from event center (km)"
    subtitle <- paste0(channel_names[[channel]], "; posterior mean and 95% interval")
    x_breaks <- pretty(range(x), n = 6)
    peak_x <- peak$mean_curve_peak_km
    peak_label <- sprintf("Peak %.1f km  |  %.3f", peak_x, peak$peak_score_mean)
    ref_line <- NULL
  }

  sec_x <- secondary_peaks$x[
    secondary_peaks$hazard == hazard &
    secondary_peaks$channel == channel &
    secondary_peaks$domain == domain
  ]
  sec_layer <- NULL
  if (length(sec_x)) {
    sec_y <- plot_dat$mean[match(sec_x, plot_dat$x)]
    sec_layer <- geom_point(
      data = data.frame(x = sec_x, mean = sec_y),
      aes(x = x, y = mean), inherit.aes = FALSE,
      shape = 21, size = 2.7, stroke = 0.9,
      color = color, fill = "white"
    )
    peak_label <- paste0(
      "● ", peak_label, "\n",
      sprintf("○ 2nd peak %+g h | %.3f", sec_x, sec_y)
    )
  } else {
    peak_label <- paste0("● ", peak_label)
  }

  fig <- ggplot(plot_dat, aes(x = x, y = mean)) +
    ref_line +
    geom_ribbon(aes(ymin = low, ymax = high), fill = color, alpha = 0.16) +
    geom_line(color = color, linewidth = 1.05) +
    geom_point(color = color, size = 1.8) +
    sec_layer +
    geom_point(data = data.frame(x = peak_x, mean = peak$peak_score_mean),
               aes(x = x, y = mean), inherit.aes = FALSE,
               shape = 21, size = 3.4, stroke = 0.9,
               color = color, fill = color) +
    annotate(
      "label", x = max(x) - 0.03 * diff(range(x)),
      y = limits[2] - 0.04 * diff(limits), label = peak_label,
      hjust = 1, vjust = 1, size = 3.5,
      linewidth = 0.2, label.padding = unit(0.18, "lines"),
      color = "grey10", fill = "white"
    ) +
    scale_x_continuous(breaks = x_breaks, limits = range(x)) +
    coord_cartesian(ylim = limits, expand = FALSE) +
    scale_y_continuous(
      breaks = seq(limits[1], limits[2], by = y_grid),
      labels = scales::label_number(accuracy = 0.01)
    ) +
    labs(
      title = paste0(titles[[hazard]], " — ", channel_names[[channel]]),
      subtitle = subtitle, x = x_label, y = "Model score"
    ) +
    base_theme

  ggsave(file.path(out_dir, file), fig, width = 7.4, height = 4.8, dpi = 300, bg = "white")
  data.frame(
    file = file, hazard = hazard, domain = domain, channel = channel,
    y_min = limits[1], y_max = limits[2],
    stringsAsFactors = FALSE
  )
}

manifest <- list()
for (hazard in hazards) {
  for (channel in c("E", "B")) {
    manifest[[length(manifest) + 1L]] <- make_one(hazard, channel, "temporal")
    manifest[[length(manifest) + 1L]] <- make_one(hazard, channel, "spatial")
  }
}
manifest <- do.call(rbind, manifest)
write.csv(manifest, file.path(out_dir, "manifest.csv"), row.names = FALSE)

files <- sort(list.files(out_dir, pattern = "\\.png$"))
if (length(files) != 16L) stop("expected 16 PNG figures, found ", length(files))
for (ch in c("E", "B")) {
  cat(sprintf("unified y scale %s (%s): [%.2f, %.2f]\n",
              ch, channel_names[[ch]], y_scale[[ch]][1], y_scale[[ch]][2]))
}
cat(paste(files, collapse = "\n"), "\n")
