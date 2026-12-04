#!/usr/bin/env Rscript
# Nested Models M1–M5: build balanced ABC-RF training set from moderate-prior simulations.
# Input:  02_simulated_data/Model_1_5_abcrf_ref.csv (set ABC_RF_REF_CSV to override)
# Output: 03_Model_Compare/abcrf_model_compare/abcrf_training_balanced_n1720.csv

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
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

n_per_model <- as.integer(Sys.getenv("N_PER_MODEL", unset = "344"))
# SEED_SUBSAMPLE is kept for backwards compatibility only; this script takes the
# first n_per_model rows per model (deterministic head, no random subsampling).
seed_subsample <- as.integer(Sys.getenv("SEED_SUBSAMPLE", unset = "20260427"))

stats_cols <- c(
  "individual_n_unique_mean", "pair_n_unique_mean",
  "not_follow_n_unique_mean", "follow_n_unique_mean",
  "follow_the_leader_n_unique_mean",
  "individual_FOP_mean", "pair_FOP_mean", "not_follow_FOP_mean",
  "follow_FOP_mean", "follow_the_leader_FOP_mean"
)

ref_path <- Sys.getenv(
  "ABC_RF_REF_CSV",
  unset = file.path(repo_root, "02_simulated_data", "Model_1_5_abcrf_ref.csv")
)
out_path <- file.path(
  script_dir, "abcrf_model_compare", "abcrf_training_balanced_n1720.csv"
)

if (!file.exists(ref_path)) {
  stop("Missing reference table: ", ref_path)
}

model_levels <- c(
  "model1_baseline_sampling",
  "model2_social_influence_sampling",
  "model3_instruction_insensitive_social_anchor_sampling",
  "model4_instruction_sensitive_shared_T_wide",
  "model5_instruction_sensitive_per_condition_T_wide"
)

combined <- read_csv(ref_path, show_col_types = FALSE) %>%
  dplyr::select(model, global_sim_id, all_of(stats_cols)) %>%
  group_by(model) %>%
  slice_head(n = n_per_model) %>%
  ungroup()

if (any(table(combined$model) != n_per_model)) {
  stop("Each model needs ", n_per_model, " rows in ", ref_path)
}

combined <- combined %>%
  mutate(model = factor(model, levels = model_levels))

dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
write_csv(combined, out_path)

cat("Source:", ref_path, "\n")
cat("Wrote:", out_path, "\n")
print(table(combined$model))
cat("Stats columns (n=", length(stats_cols), "): means only, aligned with final ABC.\n", sep = "")
cat("Selection: first ", n_per_model, " rows per model (deterministic head).\n", sep="")
