#!/usr/bin/env Rscript
# Model 5: narrow probe-informed prior + five-condition batch simulation driver.
# Engine: 00_Model_code/03_simulate_model5_five_conditions.py
#
# STATUS (verified against the files shipped in this repository):
#   * The prior ranges, joint constraints, n_model5=3000, pairs_per_group=29,
#     latency_cap=1000, n_turns=100 and burn_in=20 match the frozen table
#     02_simulated_data/Model_5_abc_ref.csv (3,000 rows, 62 columns).
#   * This driver does NOT reproduce that frozen table. The frozen table uses
#     non-deterministic seeds (random integers, e.g. 42062909) while this
#     driver uses seed = 20260530 + global_sim_id * 10000; the parameter
#     values differ row by row. The frozen table also carries a
#     weight_leader_follow column that this driver does not generate (the
#     simulator exposes it only as a legacy, unused CLI slot).
#     The seed generation and that column are not defined in any file in
#     this repository. Per the repository's reproducibility policy the
#     frozen table is kept unchanged and this difference is reported, not
#     forced into alignment.
#   * This driver writes its output under results_simulation_model5/.
#     It does NOT write to 02_simulated_data/.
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

passes_joint_constraints <- function(w_base, T_pair, anti_omega, T_not_follow) {
  if (w_base >= 9.85 && T_pair > 2.30) return(FALSE)
  if (w_base <= 9.55 && T_pair < 2.12) return(FALSE)
  if (anti_omega <= 0.44 && T_not_follow < 4.38) return(FALSE)
  if (anti_omega >= 0.48 && T_not_follow > 4.62) return(FALSE)
  TRUE
}

sample_one_model5_narrow <- function() {
  repeat {
    w_base <- runif(1, 9.2, 10.4)
    T_pair <- runif(1, 2.06, 2.34)
    anti_omega <- runif(1, 0.40, 0.50)
    T_not_follow <- runif(1, 4.30, 4.70)
    if (passes_joint_constraints(w_base, T_pair, anti_omega, T_not_follow)) break
  }
  data.frame(
    model = "model5_instruction_sensitive_per_condition_T_wide",
    model_id = 5L,
    sigma_global = runif(1, 0.28, 0.36),
    p_global = runif(1, 0.40, 0.50),
    T_individual = runif(1, 3.48, 3.72),
    T_pair = T_pair,
    T_not_follow = T_not_follow,
    T_follow = runif(1, 1.67, 1.77),
    T_ftl = runif(1, 1.93, 2.07),
    w_base = w_base,
    anti_omega = anti_omega,
    p_anchor_pair = runif(1, 0.50, 0.60),
    p_anchor_not_follow = runif(1, 0.50, 0.60),
    p_anchor_follow = runif(1, 0.87, 0.93),
    p_anchor_ftl = runif(1, 0.45, 0.55),
    weight_follower_follow = runif(1, 22, 26),
    weight_follower_ftl = runif(1, 19, 23),
    weight_leader_ftl = runif(1, 9, 11),
    stringsAsFactors = FALSE
  )
}

sample_prior_model5_narrow <- function(n, seed = 20260530L) {
  set.seed(seed)
  if (n <= 0) return(NULL)
  rows <- vector("list", n)
  for (i in seq_len(n)) rows[[i]] <- sample_one_model5_narrow()
  bind_rows(rows) %>%
    mutate(
      sim_id = row_number(),
      global_sim_id = row_number(),
      seed = BASE_SEED + global_sim_id * SEED_STRIDE
    )
}

flatten_payload_v2 <- function(payload, latency_cap = 1000L) {
  params <- payload$parameters
  pair_details <- payload$pair_details %||% list()
  row <- list(
    model = payload$model %||% "model5_instruction_sensitive_per_condition_T_wide",
    model_id = 5L,
    pairs_per_group = payload$pairs_per_group,
    seed = params$seed,
    sigma_global = params$sigma_global,
    p_global = params$p_global,
    T_individual = params$T_individual,
    T_pair = params$T_pair,
    T_not_follow = params$T_not_follow,
    T_follow = params$T_follow,
    T_ftl = params$T_ftl,
    w_base = params$w_base,
    anti_omega = params$anti_omega,
    p_anchor_pair = params$p_anchor_pair,
    p_anchor_not_follow = params$p_anchor_not_follow,
    p_anchor_follow = params$p_anchor_follow,
    p_anchor_ftl = params$p_anchor_ftl,
    weight_follower_follow = params$weight_follower_follow %||% params$omega_follow,
    weight_follower_ftl = params$weight_follower_ftl,
    weight_leader_ftl = params$weight_leader_ftl,
    latency_cap = latency_cap,
    max_candidates = params$max_candidates,
    n_turns = params$n_turns,
    burn_in = params$burn_in
  )
  for (g in group_order) {
    group_runs <- pair_details[[g]] %||% list()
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

parse_args <- function(args) {
  assets <- file.path(repo_root, "01_probe_assets")
  out <- list(
    n_model5 = 3000L,
    seed = 20260530L,
    regenerate_prior = TRUE,
    prior_csv = file.path(repo_root, "results_simulation_model5", "prior_model5_narrow.csv"),
    out_dir = file.path(repo_root, "results_simulation_model5"),
    wide_csv = file.path(repo_root, "results_simulation_model5", "model5_reference_table.csv"),
    embedding_cache = file.path(assets, "probe_embeddings_5k.npz"),
    json_file = file.path(assets, "probe_summary.json"),
    category_file = file.path(assets, "category_map.json"),
    python_bin = "python3",
    simulate_script = file.path(repo_root, "00_Model_code", "03_simulate_model5_five_conditions.py"),
    build_cache_script = file.path(repo_root, "00_Model_code", "00_build_probe_embedding_cache.py"),
    model_name = "all-MiniLM-L6-v2",
    device = "cpu",
    pairs_per_group = 29L,
    max_candidates = 5000L,
    embed_batch = 128L,
    n_clusters = 8L,
    n_turns = 100L,
    burn_in = 20L,
    latency_cap = 1000L,
    forbid_categories = "other",
    save_every = 10L,
    id_start = NA_integer_,
    id_end = NA_integer_,
    prior_only = FALSE,
    quiet = TRUE,
    save_pair_details = FALSE,
    write_wide_csv = TRUE,
    rebuild_embedding_cache = FALSE
  )
  if (length(args) == 0) return(out)
  for (a in args) {
    if (!grepl("^--", a, perl = TRUE)) next
    kv <- strsplit(sub("^--", "", a), "=", fixed = TRUE)[[1]]
    if (length(kv) != 2) next
    # Accept both --id-start (CLI style) and --id_start (config key style).
    key <- gsub("-", "_", kv[1], fixed = TRUE)
    if (key %in% names(out)) out[[key]] <- kv[2]
  }
  as_int <- function(x) as.integer(x)
  as_bool <- function(x) tolower(as.character(x)) %in% c("1", "true", "t", "yes", "y")
  out$n_model5 <- as_int(out$n_model5)
  out$seed <- as_int(out$seed)
  out$save_every <- as_int(out$save_every)
  out$id_start <- as_int(out$id_start)
  out$id_end <- as_int(out$id_end)
  out$pairs_per_group <- as_int(out$pairs_per_group)
  out$max_candidates <- as_int(out$max_candidates)
  out$embed_batch <- as_int(out$embed_batch)
  out$n_clusters <- as_int(out$n_clusters)
  out$n_turns <- as_int(out$n_turns)
  out$burn_in <- as_int(out$burn_in)
  out$latency_cap <- as_int(out$latency_cap)
  out$regenerate_prior <- as_bool(out$regenerate_prior)
  out$prior_only <- as_bool(out$prior_only)
  out$quiet <- as_bool(out$quiet)
  out$save_pair_details <- as_bool(out$save_pair_details)
  out$write_wide_csv <- as_bool(out$write_wide_csv)
  out$rebuild_embedding_cache <- as_bool(out$rebuild_embedding_cache)
  out
}

rebuild_embedding_cache <- function(cfg) {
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
  status <- system2(cmd[1], cmd[-1])
  if (!identical(status, 0L)) stop("Embedding cache build failed")
}

run_one_simulation_v2 <- function(prior_row, cfg) {
  sim_json_dir <- file.path(cfg$out_dir, "experiments")
  dir.create(sim_json_dir, recursive = TRUE, showWarnings = FALSE)
  out_json <- file.path(sim_json_dir, sprintf("sim_%05d.json", prior_row$global_sim_id))

  cmd <- c(
    cfg$python_bin,
    cfg$simulate_script,
    cfg$json_file,
    "--model-name", cfg$model_name,
    "--device", cfg$device,
    "--pairs-per-group", as.character(cfg$pairs_per_group),
    "--seed", as.character(prior_row$seed),
    "--max-candidates", as.character(cfg$max_candidates),
    "--embed-batch", as.character(cfg$embed_batch),
    "--n-clusters", as.character(cfg$n_clusters),
    "--n-turns", as.character(cfg$n_turns),
    "--burn-in", as.character(cfg$burn_in),
    "--forbid-categories", cfg$forbid_categories,
    "--sigma-global", as.character(prior_row$sigma_global),
    "--p-global", as.character(prior_row$p_global),
    "--T-individual", as.character(prior_row$T_individual),
    "--T-pair", as.character(prior_row$T_pair),
    "--T-not-follow", as.character(prior_row$T_not_follow),
    "--T-follow", as.character(prior_row$T_follow),
    "--T-ftl", as.character(prior_row$T_ftl),
    "--w-base", as.character(prior_row$w_base),
    "--anti-omega", as.character(prior_row$anti_omega),
    "--p-anchor-pair", as.character(prior_row$p_anchor_pair),
    "--p-anchor-not-follow", as.character(prior_row$p_anchor_not_follow),
    "--p-anchor-follow", as.character(prior_row$p_anchor_follow),
    "--p-anchor-ftl", as.character(prior_row$p_anchor_ftl),
    "--weight-follower-follow", as.character(prior_row$weight_follower_follow),
    "--weight-follower-ftl", as.character(prior_row$weight_follower_ftl),
    "--weight-leader-ftl", as.character(prior_row$weight_leader_ftl),
    "--out-json", out_json
  )
  if (isTRUE(cfg$save_pair_details)) cmd <- c(cmd, "--save-pair-details")
  else cmd <- c(cmd, "--no-save-pair-details")
  if (isTRUE(cfg$quiet)) cmd <- c(cmd, "--quiet")
  if (file.exists(cfg$embedding_cache)) {
    cmd <- c(cmd, "--embedding-cache", cfg$embedding_cache)
  }
  if (file.exists(cfg$category_file)) {
    cmd <- c(cmd, "--category-file", cfg$category_file)
  }

  status <- system2(cmd[1], cmd[-1])
  if (!identical(status, 0L)) {
    stop(sprintf("Simulation failed for global_sim_id=%s", prior_row$global_sim_id))
  }

  payload <- fromJSON(out_json, simplifyVector = FALSE)
  flat <- flatten_payload_v2(payload, latency_cap = cfg$latency_cap)
  flat$global_sim_id <- prior_row$global_sim_id
  flat$sim_id <- prior_row$sim_id
  flat
}

cfg <- parse_args(commandArgs(trailingOnly = TRUE))

cat("=== Model 5 narrow prior + simulation ===\n")
cat("repo_root:", repo_root, "\n")
cat("Deterministic seeds: BASE=", BASE_SEED, " STRIDE=", SEED_STRIDE, "\n", sep = "")

if (isTRUE(cfg$rebuild_embedding_cache) || !file.exists(cfg$embedding_cache)) {
  rebuild_embedding_cache(cfg)
}

if (cfg$regenerate_prior || !file.exists(cfg$prior_csv)) {
  prior_dt <- sample_prior_model5_narrow(cfg$n_model5, seed = cfg$seed)
  dir.create(dirname(cfg$prior_csv), recursive = TRUE, showWarnings = FALSE)
  write.csv(prior_dt, cfg$prior_csv, row.names = FALSE)
  cat("Wrote prior:", cfg$prior_csv, "(", nrow(prior_dt), " rows)\n", sep = "")
} else {
  prior_dt <- read.csv(cfg$prior_csv, stringsAsFactors = FALSE)
}

if (cfg$prior_only) {
  cat("Prior only.\n")
  quit(save = "no", status = 0)
}

if (!is.na(cfg$id_start) && !is.na(cfg$id_end)) {
  prior_dt <- prior_dt %>% filter(global_sim_id >= cfg$id_start, global_sim_id <= cfg$id_end)
}

dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)
summary_results <- vector("list", nrow(prior_dt))

for (i in seq_len(nrow(prior_dt))) {
  row <- prior_dt[i, , drop = FALSE]
  summary_results[[i]] <- run_one_simulation_v2(row, cfg)
  if (i %% cfg$save_every == 0L || i == nrow(prior_dt)) {
    chunk_df <- bind_rows(summary_results[seq_len(i)])
    write.csv(chunk_df, file.path(cfg$out_dir, "chunk_summary.csv"), row.names = FALSE)
    if (isTRUE(cfg$write_wide_csv)) {
      write.csv(chunk_df, cfg$wide_csv, row.names = FALSE)
      cat(sprintf("Saved %d / %d -> %s\n", i, nrow(prior_dt), cfg$wide_csv))
    }
  }
}

cat("Done:", cfg$wide_csv, "\n")
