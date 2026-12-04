#!/usr/bin/env Rscript
# Nested Models M1–M5: ABC-RF model comparison (means from Experiments 1 and 2).
# Training: 03_Model_Compare/abcrf_model_compare/abcrf_training_balanced_n1720.csv
#   (from abcrf_prepare_training.R; override with ABC_RF_TRAINING_CSV)

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
})

if (!requireNamespace("abcrf", quietly = TRUE)) {
  stop("Install package 'abcrf': install.packages('abcrf')")
}
library(abcrf)

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
} else {
  normalizePath(".", mustWork = FALSE)
}
source(file.path(script_dir, "..", "bundle_paths.R"))
repo_root <- resolve_bundle_root()

out_dir <- file.path(script_dir, "abcrf_model_compare")
ref_path <- Sys.getenv(
  "ABC_RF_TRAINING_CSV",
  unset = file.path(out_dir, "abcrf_training_balanced_n1720.csv")
)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

stats_cols <- c(
  "individual_n_unique_mean", "pair_n_unique_mean",
  "not_follow_n_unique_mean", "follow_n_unique_mean",
  "follow_the_leader_n_unique_mean",
  "individual_FOP_mean", "pair_FOP_mean", "not_follow_FOP_mean",
  "follow_FOP_mean", "follow_the_leader_FOP_mean"
)

obs <- c(
  individual_n_unique_mean = 84,
  pair_n_unique_mean = 69,
  not_follow_n_unique_mean = 54,
  follow_n_unique_mean = 48,
  follow_the_leader_n_unique_mean = 57,
  individual_FOP_mean = -0.02,
  pair_FOP_mean = 0.11,
  not_follow_FOP_mean = 0.01,
  follow_FOP_mean = 0.17,
  follow_the_leader_FOP_mean = 0.16
)

if (!file.exists(ref_path)) {
  stop(
    "Missing ABC-RF training table: ", ref_path,
    "\nRun: Rscript 03_Model_Compare/abcrf_prepare_training.R"
  )
}
ref <- read_csv(ref_path, show_col_types = FALSE)
train_df <- ref %>%
  dplyr::select(model, all_of(stats_cols)) %>%
  mutate(model = factor(model))

cat("Training rows:", nrow(train_df), "\n")
print(table(train_df$model))

ntree <- as.integer(Sys.getenv("ABC_RF_NTREES", unset = "1000"))
set.seed(20260427)

rf_fit <- abcrf(
  model ~ .,
  data = train_df,
  ntree = ntree
)

obs_df <- as.data.frame(t(obs))
pred <- predict(rf_fit, obs = obs_df, training = train_df)

vote_mat <- pred$vote
model_names <- colnames(vote_mat)
if (is.null(model_names)) {
  model_names <- levels(train_df$model)
}
vote_counts <- as.numeric(vote_mat[1, ])
names(vote_counts) <- model_names
model_probs <- as.data.frame(t(vote_counts / sum(vote_counts)))
colnames(model_probs) <- model_names

out_pred <- tibble(
  map_model = pred$allocation,
  post_prob_allocated = as.numeric(pred[["post.prob"]])
)
write_csv(model_probs, file.path(out_dir, "abcrf_vote_weights.csv"))
write_csv(out_pred, file.path(out_dir, "abcrf_human_classification.csv"))

cat("\n=== ABC-RF model weights (vote share, ", ntree, " trees) ===\n", sep = "")
print(round(model_probs, 4))
cat("\nMAP model:", as.character(pred$allocation), "\n")
cat("post.prob (allocated class):", round(pred[["post.prob"]], 4), "\n")
cat("OOB misclassification rate:", round(rf_fit$prior.err, 4), "\n")

sink(file.path(out_dir, "abcrf_fit_summary.txt"))
print(summary(rf_fit))
cat("\nOOB misclassification rate (prior.err): ", round(rf_fit$prior.err, 4), "\n", sep="")
sink()

fig_script <- file.path(script_dir, "make_figure_nested_abcrf_weights.R")
if (!file.exists(fig_script)) {
  stop(
    "Missing required ABC-RF figure script: ", fig_script,
    "\nThe model-comparison figure is a required output of this analysis."
  )
}

cat("\nGenerating ABC-RF figure...\n")
fig_stdout <- tempfile("abcrf_figure_stdout_", fileext = ".log")
fig_stderr <- tempfile("abcrf_figure_stderr_", fileext = ".log")
fig_status <- suppressWarnings(
  system2(
    "Rscript",
    shQuote(fig_script),
    stdout = fig_stdout,
    stderr = fig_stderr
  )
)
# With stdout/stderr redirected to files, system2() returns the exit status;
# on other R versions it may return output with a "status" attribute instead.
fig_code <- if (is.numeric(fig_status)) {
  as.integer(fig_status)[1]
} else {
  st <- attr(fig_status, "status")
  if (is.null(st)) 0L else as.integer(st)[1]
}
fig_output <- c(
  if (file.exists(fig_stdout)) readLines(fig_stdout, warn = FALSE) else character(0),
  if (file.exists(fig_stderr)) readLines(fig_stderr, warn = FALSE) else character(0)
)
if (length(fig_output) > 0L) cat(paste(fig_output, collapse = "\n"), "\n")
unlink(c(fig_stdout, fig_stderr))

if (is.na(fig_code) || fig_code != 0L) {
  stop(
    "ABC-RF figure generation failed (Rscript exit status ", fig_code, "):\n",
    paste(fig_output, collapse = "\n"),
    call. = FALSE
  )
}

cat("\nOutputs:", out_dir, "\n")
