# Same Lab interpolation / clamping / decimal precision as frozen 04_revision_data.R.
args <- commandArgs(trailingOnly=TRUE)
root <- args[[1]]
d <- read.csv(file.path(root, "tables", "display_values.csv"), stringsAsFactors=FALSE)
s <- read.csv(file.path(root, "config", "frozen_scales.csv"), stringsAsFactors=FALSE)
palette <- readLines(file.path(root, "config", "heatmap_palette.txt"))
ramp <- grDevices::colorRamp(palette, space="Lab")
d$fill_hex <- "#D9D9D9"
d$text_colour <- "black"  # Reference compact figure: all labels black, including NA.
d$normalized_color <- NA_real_
d$display_label <- "NA"
d$display_digits <- NA_integer_
for (metric in unique(d$metric)) {
  scale <- s[s$metric == metric, ]
  stopifnot(nrow(scale) == 1L, scale$transform == "log10", scale$oob == "squish")
  idx <- which(d$metric == metric & is.finite(d$median_value))
  # Preserve explicit zero as a numeric observation, squished to the low endpoint.
  z <- (log10(d$median_value[idx]) - log10(scale$vmin)) /
    (log10(scale$vmax) - log10(scale$vmin))
  z <- pmin(1, pmax(0, z))
  rgb <- ramp(z)
  d$fill_hex[idx] <- grDevices::rgb(rgb[,1], rgb[,2], rgb[,3], maxColorValue=255)
  d$normalized_color[idx] <- z
  digits <- ifelse(abs(d$median_value[idx]) >= 100, 1L, 2L)
  tiny <- d$median_value[idx] != 0 & round(d$median_value[idx], digits) == 0
  digits[tiny] <- pmax(3L, ceiling(-log10(abs(d$median_value[idx][tiny]))) + 1L)
  d$display_digits[idx] <- digits
  d$display_label[idx] <- mapply(function(x, n) formatC(x, format="f", digits=n),
                               d$median_value[idx], digits, USE.NAMES=FALSE)
}
write.csv(d, file.path(root, "tables", "plot_values.csv"), row.names=FALSE, na="")
writeLines(capture.output(sessionInfo()), file.path(root, "audit", "R_sessionInfo.txt"))
