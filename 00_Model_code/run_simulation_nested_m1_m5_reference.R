#!/usr/bin/env Rscript
# Nested Models M1-M5: moderate-prior batch simulation driver (five conditions).
# Engine: 00_Model_code/02_simulate_nested_m1_m5.py
#
# STATUS (verified against the files shipped in this repository):
#   * sample_prior_5models_wide(500, 20260530) reproduces every value of
#     02_simulated_data/Model_1_5_prior.csv (2,500 rows, column names and
#     model labels identical; max numeric difference 5e-14 from CSV writing).
#   * This driver writes its output under results_simulation_nested_m1_m5/.
#     It does NOT write to 02_simulated_data/. The frozen reference table
#     Model_1_5_abcrf_ref.csv (2,127 rows, 41 columns) is a filtered,
#     column-reduced version of the 2,500-row simulation output. The
#     filtering rule and the column-reduction step are NOT defined in any
#     file in this repository, so this driver cannot by itself rebuild the
#     frozen reference table. See README.md ("Simulation drivers").
#   * Requires the optional Python dependencies in requirements.txt; not
#     executed by run_all.sh and not run in CI.

suppressPackageStartupMessages({
  library(dplyr)
  library(jsonlite)
})

`%||%` <- function(x, y) if (is.null(x)) y else x

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
} else {
  normalizePath(".", mustWork = FALSE)
}
source(file.path(script_dir, "..", "bundle_paths.R"), local = TRUE)
repo_root <- resolve_bundle_root()

source(file.path(script_dir, "pair_summary_lib.R"), local = FALSE)

BASE_SEED <- 20260530L
SEED_STRIDE <- 10000L

COMPARISON_RANGES <- list(
  sigma_global = c(0.15, 0.50),
  p_global = c(0.25, 0.65),
  T_individual = c(2.50, 5.00),
  T_pair = c(1.20, 3.50),
  T_not_follow = c(3.00, 6.00),
  T_follow = c(1.00, 2.50),
  T_ftl = c(1.20, 3.00),
  T_shared = c(1.50, 5.00),
  p_anchor_pair = c(0.20, 0.80),
  p_anchor_not_follow = c(0.20, 0.80),
  p_anchor_follow = c(0.60, 0.98),
  p_anchor_ftl = c(0.20, 0.75),
  w_base = c(4.0, 18.0),
  anti_omega = c(0.20, 0.75),
  omega_follow = c(12, 35),
  weight_follower = c(12, 35),
  weight_leader = c(4.0, 16.0)
)

ru <- function(n, r) runif(n, r[1], r[2])

col_for_group <- function(prefix, group_name) {
  if (prefix == "T" && group_name == "follow_the_leader") return("T_ftl")
  if (prefix == "T") return(paste0("T_", group_name))
  if (prefix == "sigma_global") return(paste0("sigma_global_", group_name))
  if (prefix == "p_global") return(paste0("p_global_", group_name))
  stop("Unknown prefix: ", prefix)
}

sample_one_m1_wide <- function() {
  data.frame(
    model = "model1_baseline_sampling",
    comparison_model = "m1",
    sigma_global = ru(1, COMPARISON_RANGES$sigma_global),
    p_global = ru(1, COMPARISON_RANGES$p_global),
    T_individual = ru(1, COMPARISON_RANGES$T_individual),
    T_pair = NA_real_, T_not_follow = NA_real_, T_follow = NA_real_, T_ftl = NA_real_,
    T_shared = NA_real_,
    w_base = NA_real_, anti_omega = NA_real_,
    p_anchor_pair = NA_real_, p_anchor_not_follow = NA_real_,
    p_anchor_follow = NA_real_, p_anchor_ftl = NA_real_,
    weight_follower_follow = NA_real_,
    weight_follower_ftl = NA_real_, weight_leader_ftl = NA_real_,
    stringsAsFactors = FALSE
  )
}

sample_one_m2_wide <- function() {
  data.frame(
    model = "model2_social_influence_sampling",
    comparison_model = "m2",
    sigma_global = NA_real_,
    p_global = NA_real_,
    T_individual = ru(1, COMPARISON_RANGES$T_individual),
    T_pair = ru(1, COMPARISON_RANGES$T_pair),
    T_not_follow = ru(1, COMPARISON_RANGES$T_not_follow),
    T_follow = ru(1, COMPARISON_RANGES$T_follow),
    T_ftl = ru(1, COMPARISON_RANGES$T_ftl),
    T_shared = NA_real_,
    w_base = NA_real_, anti_omega = NA_real_,
    p_anchor_pair = NA_real_, p_anchor_not_follow = NA_real_,
    p_anchor_follow = NA_real_, p_anchor_ftl = NA_real_,
    weight_follower_follow = NA_real_,
    weight_follower_ftl = NA_real_, weight_leader_ftl = NA_real_,
    stringsAsFactors = FALSE
  ) %>%
    mutate(
      sigma_global_individual = ru(1, COMPARISON_RANGES$sigma_global),
      sigma_global_pair = ru(1, COMPARISON_RANGES$sigma_global),
      sigma_global_not_follow = ru(1, COMPARISON_RANGES$sigma_global),
      sigma_global_follow = ru(1, COMPARISON_RANGES$sigma_global),
      sigma_global_follow_the_leader = ru(1, COMPARISON_RANGES$sigma_global),
      p_global_individual = ru(1, COMPARISON_RANGES$p_global),
      p_global_pair = ru(1, COMPARISON_RANGES$p_global),
      p_global_not_follow = ru(1, COMPARISON_RANGES$p_global),
      p_global_follow = ru(1, COMPARISON_RANGES$p_global),
      p_global_follow_the_leader = ru(1, COMPARISON_RANGES$p_global)
    )
}

sample_one_m3_wide <- function() {
  T_all <- ru(1, COMPARISON_RANGES$T_shared)
  data.frame(
    model = "model3_instruction_insensitive_social_anchor_sampling",
    comparison_model = "m3",
    sigma_global = ru(1, COMPARISON_RANGES$sigma_global),
    p_global = ru(1, COMPARISON_RANGES$p_global),
    T_individual = T_all,
    T_pair = T_all,
    T_not_follow = T_all,
    T_follow = T_all,
    T_ftl = T_all,
    T_shared = T_all,
    w_base = ru(1, COMPARISON_RANGES$w_base),
    anti_omega = ru(1, COMPARISON_RANGES$anti_omega),
    p_anchor_pair = ru(1, COMPARISON_RANGES$p_anchor_pair),
    p_anchor_not_follow = ru(1, COMPARISON_RANGES$p_anchor_not_follow),
    p_anchor_follow = ru(1, COMPARISON_RANGES$p_anchor_follow),
    p_anchor_ftl = ru(1, COMPARISON_RANGES$p_anchor_ftl),
    weight_follower_follow = NA_real_,
    weight_follower_ftl = NA_real_, weight_leader_ftl = NA_real_,
    stringsAsFactors = FALSE
  )
}

# global_sim_id 1501–2000: per-condition T (richest instruction-sensitive)
sample_one_m5_wide <- function() {
  data.frame(
    model = "model5_instruction_sensitive_per_condition_T_wide",
    comparison_model = "m5",
    sigma_global = ru(1, COMPARISON_RANGES$sigma_global),
    p_global = ru(1, COMPARISON_RANGES$p_global),
    T_individual = ru(1, COMPARISON_RANGES$T_individual),
    T_pair = ru(1, COMPARISON_RANGES$T_pair),
    T_not_follow = ru(1, COMPARISON_RANGES$T_not_follow),
    T_follow = ru(1, COMPARISON_RANGES$T_follow),
    T_ftl = ru(1, COMPARISON_RANGES$T_ftl),
    T_shared = NA_real_,
    w_base = ru(1, COMPARISON_RANGES$w_base),
    anti_omega = ru(1, COMPARISON_RANGES$anti_omega),
    p_anchor_pair = ru(1, COMPARISON_RANGES$p_anchor_pair),
    p_anchor_not_follow = ru(1, COMPARISON_RANGES$p_anchor_not_follow),
    p_anchor_follow = ru(1, COMPARISON_RANGES$p_anchor_follow),
    p_anchor_ftl = ru(1, COMPARISON_RANGES$p_anchor_ftl),
    weight_follower_follow = ru(1, COMPARISON_RANGES$omega_follow),
    weight_follower_ftl = ru(1, COMPARISON_RANGES$weight_follower),
    weight_leader_ftl = ru(1, COMPARISON_RANGES$weight_leader),
    stringsAsFactors = FALSE
  )
}

# global_sim_id 2001–2500: shared T + full social weights
sample_one_m4_wide <- function() {
  T_all <- ru(1, COMPARISON_RANGES$T_shared)
  data.frame(
    model = "model4_instruction_sensitive_shared_T_wide",
    comparison_model = "m4",
    sigma_global = ru(1, COMPARISON_RANGES$sigma_global),
    p_global = ru(1, COMPARISON_RANGES$p_global),
    T_individual = T_all,
    T_pair = T_all,
    T_not_follow = T_all,
    T_follow = T_all,
    T_ftl = T_all,
    T_shared = T_all,
    w_base = ru(1, COMPARISON_RANGES$w_base),
    anti_omega = ru(1, COMPARISON_RANGES$anti_omega),
    p_anchor_pair = ru(1, COMPARISON_RANGES$p_anchor_pair),
    p_anchor_not_follow = ru(1, COMPARISON_RANGES$p_anchor_not_follow),
    p_anchor_follow = ru(1, COMPARISON_RANGES$p_anchor_follow),
    p_anchor_ftl = ru(1, COMPARISON_RANGES$p_anchor_ftl),
    weight_follower_follow = ru(1, COMPARISON_RANGES$omega_follow),
    weight_follower_ftl = ru(1, COMPARISON_RANGES$weight_follower),
    weight_leader_ftl = ru(1, COMPARISON_RANGES$weight_leader),
    stringsAsFactors = FALSE
  )
}

sample_prior_5models_wide <- function(n_per_model = 100L, seed = 20260530L) {
  set.seed(seed)
  blocks <- list(
    sample_one_m1_wide,
    sample_one_m2_wide,
    sample_one_m3_wide,
    sample_one_m5_wide,
    sample_one_m4_wide
  )
  rows <- lapply(blocks, function(f) {
    lapply(seq_len(n_per_model), function(i) f())
  })
  bind_rows(unlist(rows, recursive = FALSE)) %>%
    mutate(
      sim_id = row_number(),
      global_sim_id = row_number(),
      seed = BASE_SEED + global_sim_id * SEED_STRIDE
    )
}

flatten_payload_wide <- function(payload, latency_cap = 1000L) {
  params <- payload$parameters
  if (is.null(params) && !is.null(payload$pair_details)) {
    params <- list(seed = NA)
  }
  row <- list(
    model = payload$model %||% NA_character_,
    comparison_model = payload$comparison_model %||% NA_character_,
    pairs_per_group = payload$pairs_per_group %||% NA_integer_,
    seed = params$seed %||% NA_integer_
  )
  for (g in group_order) {
    group_runs <- payload$pair_details[[g]] %||% list()
    group_summaries <- lapply(group_runs, summarize_pair_detail, latency_cap = latency_cap)
    row[[paste0(g, "_truncated_rate")]] <- safe_mean(vapply(group_summaries, function(x) as.numeric(x$truncated), numeric(1)))
    row[[paste0(g, "_n_turns_mean")]] <- safe_mean(vapply(group_summaries, function(x) x$n_turns, numeric(1)))
    row[[paste0(g, "_n_turns_sd")]] <- safe_sd(vapply(group_summaries, function(x) x$n_turns, numeric(1)))
    row[[paste0(g, "_n_unique_mean")]] <- safe_mean(vapply(group_summaries, function(x) x$n_unique, numeric(1)))
    row[[paste0(g, "_n_unique_sd")]] <- safe_sd(vapply(group_summaries, function(x) x$n_unique, numeric(1)))
    row[[paste0(g, "_FOP_mean")]] <- safe_mean(vapply(group_summaries, function(x) x$FOP_mean, numeric(1)))
    row[[paste0(g, "_FOP_sd")]] <- safe_sd(vapply(group_summaries, function(x) x$FOP_mean, numeric(1)))
  }
  as.data.frame(row, stringsAsFactors = FALSE)
}

bind_prior_to_flat <- function(flat, prior_row) {
  skip <- c("model", "comparison_model", "pairs_per_group", "seed")
  for (nm in names(prior_row)) {
    if (nm %in% skip) next
    flat[[nm]] <- prior_row[[nm]]
  }
  flat$seed <- prior_row$seed
  flat
}

parse_args_wide <- function(args) {
  assets <- file.path(repo_root, "01_probe_assets")
  out <- list(
    n_per_model = 500L,
    seed = 20260530L,
    regenerate_prior = FALSE,
    prior_csv = file.path(repo_root, "02_simulated_data", "Model_1_5_prior.csv"),
    out_dir = file.path(repo_root, "results_simulation_nested_m1_m5"),
    wide_csv = file.path(repo_root, "results_simulation_nested_m1_m5", "reference_table.csv"),
    embedding_cache = file.path(assets, "probe_embeddings_5k.npz"),
    json_file = file.path(assets, "probe_summary.json"),
    category_file = file.path(assets, "category_map.json"),
    rebuild_embedding_cache = FALSE,
    python_bin = "python3",
    simulate_script = file.path(repo_root, "00_Model_code", "02_simulate_nested_m1_m5.py"),
    build_cache_script = file.path(repo_root, "00_Model_code", "00_build_probe_embedding_cache.py"),
    model_name = "all-MiniLM-L6-v2",
    device = "cpu",
    pairs_per_group = 29L,
    max_candidates = 5000L,
    embed_batch = 128L,
    n_turns = 100L,
    burn_in = 20L,
    latency_cap = 1000L,
    forbid_categories = "other",
    save_every = 5L,
    id_start = NA_integer_,
    id_end = NA_integer_,
    prior_only = FALSE,
    quiet = TRUE,
    write_wide_csv = TRUE
  )
  if (length(args) == 0) return(out)
  for (a in args) {
    if (!grepl("^--", a)) next
    kv <- strsplit(sub("^--", "", a), "=", fixed = TRUE)[[1]]
    if (length(kv) != 2) next
    # Accept both --id-start (CLI style) and --id_start (config key style).
    key <- gsub("-", "_", kv[1], fixed = TRUE)
    if (key %in% names(out)) out[[key]] <- kv[2]
  }
  out$n_per_model <- as.integer(out$n_per_model)
  out$seed <- as.integer(out$seed)
  out$save_every <- as.integer(out$save_every)
  out$id_start <- as.integer(out$id_start)
  out$id_end <- as.integer(out$id_end)
  out$pairs_per_group <- as.integer(out$pairs_per_group)
  out$max_candidates <- as.integer(out$max_candidates)
  out$embed_batch <- as.integer(out$embed_batch)
  out$n_turns <- as.integer(out$n_turns)
  out$burn_in <- as.integer(out$burn_in)
  out$latency_cap <- as.integer(out$latency_cap)
  out$regenerate_prior <- tolower(as.character(out$regenerate_prior)) %in% c("1", "true", "t", "yes")
  out$prior_only <- tolower(as.character(out$prior_only)) %in% c("1", "true", "t", "yes")
  out$quiet <- tolower(as.character(out$quiet)) %in% c("1", "true", "t", "yes")
  out$write_wide_csv <- tolower(as.character(out$write_wide_csv)) %in% c("1", "true", "t", "yes")
  out$rebuild_embedding_cache <- tolower(as.character(out$rebuild_embedding_cache)) %in%
    c("1", "true", "t", "yes")
  out
}

rebuild_embedding_cache <- function(cfg) {
  if (!file.exists(cfg$build_cache_script)) {
    stop("Missing: ", cfg$build_cache_script)
  }
  cmd <- c(
    cfg$python_bin, cfg$build_cache_script,
    "--json-file", cfg$json_file,
    "--category-file", cfg$category_file,
    "--out", cfg$embedding_cache,
    "--max-candidates", as.character(cfg$max_candidates),
    "--model-name", cfg$model_name,
    "--device", cfg$device,
    "--embed-batch", as.character(cfg$embed_batch)
  )
  cat("Rebuilding embedding cache...\n")
  status <- system2(cmd[1], cmd[-1])
  if (!identical(status, 0L)) stop("Embedding cache build failed")
  invisible(NULL)
}

run_one_simulation_wide <- function(prior_row, cfg) {
  sim_json_dir <- file.path(cfg$out_dir, "experiments")
  dir.create(sim_json_dir, recursive = TRUE, showWarnings = FALSE)
  out_json <- file.path(sim_json_dir, sprintf("sim_%05d.json", prior_row$global_sim_id))

  fill_T <- function(nm, default = prior_row$T_individual) {
    val <- prior_row[[nm]]
    if (is.na(val)) as.character(default) else as.character(val)
  }

  cmd <- c(
    cfg$python_bin,
    cfg$simulate_script,
    cfg$json_file,
    "--comparison-model", prior_row$comparison_model,
    "--model-name", cfg$model_name,
    "--device", cfg$device,
    "--pairs-per-group", as.character(cfg$pairs_per_group),
    "--seed", as.character(prior_row$seed),
    "--max-candidates", as.character(cfg$max_candidates),
    "--embed-batch", as.character(cfg$embed_batch),
    "--n-turns", as.character(cfg$n_turns),
    "--burn-in", as.character(cfg$burn_in),
    "--forbid-categories", cfg$forbid_categories,
    "--T-individual", fill_T("T_individual"),
    "--T-pair", fill_T("T_pair"),
    "--T-not-follow", fill_T("T_not_follow"),
    "--T-follow", fill_T("T_follow"),
    "--T-ftl", fill_T("T_ftl"),
    "--w-base", as.character(if (is.na(prior_row$w_base)) 10 else prior_row$w_base),
    "--anti-omega", as.character(if (is.na(prior_row$anti_omega)) 0.45 else prior_row$anti_omega),
    "--p-anchor-pair", as.character(if (is.na(prior_row$p_anchor_pair)) 0.5 else prior_row$p_anchor_pair),
    "--p-anchor-not-follow", as.character(if (is.na(prior_row$p_anchor_not_follow)) 0.5 else prior_row$p_anchor_not_follow),
    "--p-anchor-follow", as.character(if (is.na(prior_row$p_anchor_follow)) 0.5 else prior_row$p_anchor_follow),
    "--p-anchor-ftl", as.character(if (is.na(prior_row$p_anchor_ftl)) 0.5 else prior_row$p_anchor_ftl),
    "--weight-follower-follow", as.character(if (is.na(prior_row$weight_follower_follow)) 20 else prior_row$weight_follower_follow),
    "--weight-follower-ftl", as.character(if (is.na(prior_row$weight_follower_ftl)) 20 else prior_row$weight_follower_ftl),
    "--weight-leader-ftl", as.character(if (is.na(prior_row$weight_leader_ftl)) 10 else prior_row$weight_leader_ftl),
    "--out-json", out_json
  )

  if (!is.na(prior_row$T_shared)) {
    cmd <- c(cmd, "--T-shared", as.character(prior_row$T_shared))
  }

  if (prior_row$comparison_model == "m2") {
    for (g in group_order) {
      sg <- prior_row[[col_for_group("sigma_global", g)]]
      pg <- prior_row[[col_for_group("p_global", g)]]
      if (!is.na(sg)) cmd <- c(cmd, sprintf("--sigma-global-%s", g), as.character(sg))
      if (!is.na(pg)) cmd <- c(cmd, sprintf("--p-global-%s", g), as.character(pg))
    }
    cmd <- c(cmd, "--sigma-global", as.character(prior_row$sigma_global_individual))
    cmd <- c(cmd, "--p-global", as.character(prior_row$p_global_individual))
  } else {
    cmd <- c(cmd, "--sigma-global", as.character(prior_row$sigma_global))
    cmd <- c(cmd, "--p-global", as.character(prior_row$p_global))
  }

  if (isTRUE(cfg$quiet)) cmd <- c(cmd, "--quiet")
  if (!is.na(cfg$embedding_cache) && nzchar(cfg$embedding_cache) && file.exists(cfg$embedding_cache)) {
    cmd <- c(cmd, "--embedding-cache", cfg$embedding_cache)
  }
  if (file.exists(cfg$category_file)) {
    cmd <- c(cmd, "--category-file", cfg$category_file)
  }

  status <- system2(cmd[1], cmd[-1])
  if (!identical(status, 0L)) {
    stop(sprintf("Simulation failed global_sim_id=%s model=%s", prior_row$global_sim_id, prior_row$model))
  }

  payload <- fromJSON(out_json, simplifyVector = FALSE)
  flat <- flatten_payload_wide(payload, latency_cap = cfg$latency_cap)
  flat <- bind_prior_to_flat(flat, prior_row)
  flat$global_sim_id <- prior_row$global_sim_id
  flat$sim_id <- prior_row$sim_id
  flat
}

cfg <- parse_args_wide(commandArgs(trailingOnly = TRUE))

cat("=== Moderate-prior M1–M5 comparison ===\n")
cat("repo_root:", repo_root, "\n")
cat("seed stride:", SEED_STRIDE, "\n")

if (isTRUE(cfg$rebuild_embedding_cache)) {
  rebuild_embedding_cache(cfg)
} else if (!file.exists(cfg$embedding_cache)) {
  cat("Embedding cache missing; rebuilding...\n")
  rebuild_embedding_cache(cfg)
}

if (cfg$regenerate_prior || !file.exists(cfg$prior_csv)) {
  prior_dt <- sample_prior_5models_wide(cfg$n_per_model, seed = cfg$seed)
  dir.create(dirname(cfg$prior_csv), recursive = TRUE, showWarnings = FALSE)
  write.csv(prior_dt, cfg$prior_csv, row.names = FALSE)
  cat("Wrote prior:", cfg$prior_csv, "(", nrow(prior_dt), " rows)\n", sep = "")
} else {
  prior_dt <- read.csv(cfg$prior_csv, stringsAsFactors = FALSE)
}

if (cfg$prior_only) {
  cat("Prior only. Rows:", nrow(prior_dt), "\n")
  quit(save = "no", status = 0)
}

if (!is.na(cfg$id_start) && !is.na(cfg$id_end)) {
  prior_dt <- prior_dt %>% filter(global_sim_id >= cfg$id_start, global_sim_id <= cfg$id_end)
}

dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)
results <- vector("list", nrow(prior_dt))

for (i in seq_len(nrow(prior_dt))) {
  row <- prior_dt[i, , drop = FALSE]
  cat(sprintf("[%d/%d] %s sim_id=%s seed=%s\n", i, nrow(prior_dt), row$model, row$sim_id, row$seed))
  results[[i]] <- run_one_simulation_wide(row, cfg)
  if (i %% cfg$save_every == 0L || i == nrow(prior_dt)) {
    chunk <- bind_rows(results[seq_len(i)])
    write.csv(chunk, file.path(cfg$out_dir, "chunk_summary.csv"), row.names = FALSE)
    if (isTRUE(cfg$write_wide_csv)) {
      write.csv(chunk, cfg$wide_csv, row.names = FALSE)
      cat("  ->", cfg$wide_csv, "\n")
    }
  }
}

cat("Done. Comparison table:", cfg$wide_csv, "\n")
