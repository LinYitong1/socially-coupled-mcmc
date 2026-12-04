#!/usr/bin/env Rscript
# Verify that the independent Python PPC simulator computes the ten
# condition-level summary statistics exactly as the project's R helpers do.
#
# It reads raw pair-level event JSON produced by
#   python3 04_Posterior_check/run_model5_posterior_predictive.py --raw-events-draws N
# and recomputes the statistics with 00_Model_code/pair_summary_lib.R, the same
# helper used by the batch simulation drivers.  It then compares those values
# with model5_posterior_predictive_summary.csv.
#
# Usage:
#   Rscript 04_Posterior_check/verify_ppc_summary_with_r.R
#   Rscript 04_Posterior_check/verify_ppc_summary_with_r.R 2   # draw_id 2

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(jsonlite)
  library(tibble)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
} else {
  normalizePath(".", mustWork = FALSE)
}
source(file.path(script_dir, "..", "bundle_paths.R"))
repo_root <- resolve_bundle_root()
source(file.path(repo_root, "00_Model_code", "pair_summary_lib.R"), local = FALSE)

cli <- commandArgs(trailingOnly = TRUE)
draw_id <- if (length(cli)) as.integer(cli[1]) else 1L
raw_path <- file.path(script_dir, "ppc_raw_events",
                      sprintf("draw_%05d_pair_events.json", draw_id))
summary_path <- file.path(script_dir, "model5_posterior_predictive_summary.csv")
partial_path <- file.path(script_dir, "ppc_partial",
                          sprintf("draw_%05d.csv", draw_id))
if (!file.exists(raw_path)) stop("Raw event JSON not found: ", raw_path)
if (!file.exists(summary_path) && !file.exists(partial_path)) {
  stop("Neither PPC summary CSV nor per-draw checkpoint found for draw_id ", draw_id)
}

payload <- fromJSON(raw_path, simplifyVector = FALSE)
stats_cols <- c(
  "individual_n_unique_mean", "pair_n_unique_mean", "not_follow_n_unique_mean",
  "follow_n_unique_mean", "follow_the_leader_n_unique_mean",
  "individual_FOP_mean", "pair_FOP_mean", "not_follow_FOP_mean",
  "follow_FOP_mean", "follow_the_leader_FOP_mean"
)

# Same aggregation as run_simulation_model5_narrow_prior.R::flatten_payload_v2.
r_stats <- setNames(numeric(length(stats_cols)), stats_cols)
for (g in group_order) {
  runs <- payload$pair_details[[g]] %||% list()
  s <- lapply(runs, summarize_pair_detail, latency_cap = 1000L)
  n_unique <- vapply(s, function(x) x$n_unique, numeric(1))
  fop <- vapply(s, function(x) x$FOP_mean, numeric(1))
  r_stats[[paste0(g, "_n_unique_mean")]] <- safe_mean(n_unique)
  r_stats[[paste0(g, "_FOP_mean")]] <- safe_mean(fop)
}

if (file.exists(summary_path)) {
  py <- read_csv(summary_path, show_col_types = FALSE) %>%
    filter(draw_id == !!draw_id)
  if (nrow(py) != 1L) stop("Expected exactly one summary row for draw_id ", draw_id)
  py_values <- as.numeric(py[1, stats_cols])
  py_source <- summary_path
} else {
  # During a long run the final CSV is not written yet; aggregate the
  # per-draw checkpoint with the same safe_mean() helper instead.
  pairs <- read_csv(partial_path, show_col_types = FALSE)
  py_values <- vapply(stats_cols, function(s) {
    g <- sub("_(n_unique|FOP)_mean$", "", s)
    col <- if (endsWith(s, "n_unique_mean")) "n_unique" else "FOP_mean"
    safe_mean(pairs[[col]][pairs$condition_code == g])
  }, numeric(1))
  py_source <- partial_path
}

cmp <- data.frame(
  statistic = stats_cols,
  R_value = as.numeric(r_stats[stats_cols]),
  Python_value = as.numeric(py_values),
  stringsAsFactors = FALSE
) %>%
  mutate(abs_diff = abs(R_value - Python_value))

cat("=== Summary-statistic cross-validation (draw_id =", draw_id, ") ===\n")
cat("Raw events :", raw_path, "\n")
cat("Python data:", py_source, "\n")
cat("R helper   : 00_Model_code/pair_summary_lib.R (latency_cap = 1000)\n\n")
print(cmp, row.names = FALSE, digits = 12)
cat("\nMax |R - Python| =", format(max(cmp$abs_diff), digits = 12), "\n")
if (max(cmp$abs_diff) > 1e-9) {
  stop("Python PPC summary statistics do NOT match the R helper")
}
cat("PASS: the independently re-simulated PPC statistics are computed\n")
cat("      identically to the original Model 5 reference table.\n")
