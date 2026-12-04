#!/usr/bin/env Rscript
# Model 5: rejection ABC + independent posterior predictive checks (PPC).
# Inputs:
#   02_simulated_data/Model_5_abc_ref.csv                     (3,000 frozen prior simulations)
#   04_Posterior_check/model5_posterior_predictive_summary.csv (150 re-simulated draws)
# Outputs (04_Posterior_check/):
#   model5_accepted_posterior_draws.csv   (150 accepted draws from fit$unadj.values)
#   model5_posterior_predictive_fit.csv   (10 statistics, observed vs predictive)
#   abc_ppc/figures/                     (journal figures)
#
# The ABC parameter inference, the tolerance and the posterior parameter
# estimates are unchanged.  PPC statistics now come from independent
# re-simulations of each accepted draw (run_model5_posterior_predictive.py),
# never from the reference-table statistics of the accepted rows.

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(abc)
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

ref_path <- file.path(repo_root, "02_simulated_data", "Model_5_abc_ref.csv")
out_dir <- file.path(script_dir, "abc_ppc")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

set.seed(20260426)

ref <- read_csv(ref_path, show_col_types = FALSE)

stats_cols <- c(
  "individual_n_unique_mean", "pair_n_unique_mean", "not_follow_n_unique_mean",
  "follow_n_unique_mean", "follow_the_leader_n_unique_mean",
  "individual_FOP_mean", "pair_FOP_mean", "not_follow_FOP_mean",
  "follow_FOP_mean", "follow_the_leader_FOP_mean"
)

param_cols <- c(
  "sigma_global", "p_global",
  "T_individual", "T_pair", "T_not_follow", "T_follow", "T_ftl",
  "w_base", "anti_omega",
  "p_anchor_pair", "p_anchor_not_follow", "p_anchor_follow", "p_anchor_ftl",
  "weight_follower_follow",
  "weight_follower_ftl", "weight_leader_ftl"
)

# Paper-facing condition labels (code names in statistic column unchanged for ABC).
condition_paper_labels <- c(
  individual = "Nominal",
  pair = "Interactive",
  follow = "Follow",
  follow_the_leader = "Follow the Leader",
  not_follow = "Not Follow"
)

measure_paper_labels <- c(
  n_unique = "Number of unique items",
  FOP = "Pr(Follow)"
)

label_ppc_row <- function(statistic) {
  parsed <- list(
    list(suffix = "_n_unique_mean", measure_code = "n_unique", summary_type = "mean"),
    list(suffix = "_n_unique_sd", measure_code = "n_unique", summary_type = "sd"),
    list(suffix = "_FOP_mean", measure_code = "FOP", summary_type = "mean"),
    list(suffix = "_FOP_sd", measure_code = "FOP", summary_type = "sd")
  )
  hit <- NULL
  for (p in parsed) {
    if (endsWith(statistic, p$suffix)) {
      hit <- p
      condition_code <- sub(paste0(p$suffix, "$"), "", statistic)
      break
    }
  }
  if (is.null(hit)) {
    return(data.frame(
      condition_code = NA_character_,
      condition = NA_character_,
      measure_code = NA_character_,
      measure = statistic,
      summary = NA_character_,
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    condition_code = condition_code,
    condition = unname(condition_paper_labels[condition_code]),
    measure_code = hit$measure_code,
    measure = unname(measure_paper_labels[hit$measure_code]),
    summary = if (hit$summary_type == "mean") "Mean" else "SD",
    stringsAsFactors = FALSE
  )
}

ppc_display_order <- c(
  "individual_n_unique_mean", "individual_FOP_mean",
  "pair_n_unique_mean", "pair_FOP_mean",
  "follow_n_unique_mean", "follow_FOP_mean",
  "follow_the_leader_n_unique_mean", "follow_the_leader_FOP_mean",
  "not_follow_n_unique_mean", "not_follow_FOP_mean"
)

# Shortest-window 95% HDI on accepted-simulation values (empirical; no extra packages).
empirical_hdi <- function(x, cred_mass = 0.95) {
  x <- sort(x[is.finite(x)])
  n <- length(x)
  if (n == 0) return(c(low = NA_real_, high = NA_real_))
  if (n == 1) return(c(low = x[1], high = x[1]))
  n_hdi <- max(2L, ceiling(cred_mass * n))
  if (n_hdi >= n) return(c(low = x[1], high = x[n]))
  lo_idx <- seq_len(n - n_hdi + 1L)
  hi_idx <- lo_idx + n_hdi - 1L
  w <- x[hi_idx] - x[lo_idx]
  j <- which.min(w)
  c(low = x[lo_idx[j]], high = x[hi_idx[j]])
}

ppc_cred_mass <- as.numeric(Sys.getenv("PPC_CRED_MASS", unset = "0.95"))
if (!is.finite(ppc_cred_mass) || ppc_cred_mass <= 0 || ppc_cred_mass >= 1) {
  stop("PPC_CRED_MASS must be in (0, 1); got: ", Sys.getenv("PPC_CRED_MASS", unset = ""))
}

format_ppc_table <- function(ppc_df) {
  rows <- lapply(seq_len(nrow(ppc_df)), function(i) {
    lbl <- label_ppc_row(ppc_df$statistic[i])
    cbind(
      lbl,
      ppc_df[i, setdiff(names(ppc_df), "statistic"), drop = FALSE],
      statistic = ppc_df$statistic[i]
    )
  })
  out <- bind_rows(rows)
  out <- out[, c(
    "condition", "measure", "summary",
    "observed", "ppc_mean", "ppc_median",
    "ppc_q025", "ppc_q975", "observed_inside_95_interval",
    "ppc_hdi_low", "ppc_hdi_high", "observed_inside_hdi",
    "statistic"
  )]
  out[match(ppc_display_order, out$statistic), , drop = FALSE]
}

print_ppc_console <- function(ppc_labeled, tol_value, n_accept, n_stats) {
  cat("\n=== Posterior predictive check (Model 5, tol =", tol_value, ", n_accept =", n_accept, ") ===\n")
  cat("ABC distance: ", n_stats, " per-condition means (unique items + Pr(Follow)).\n", sep = "")
  cat("Pr(Follow) targets = simulated FOP_mean.\n\n")

  show <- ppc_labeled[, c(
    "condition", "measure", "observed", "ppc_mean", "ppc_median",
    "ppc_q025", "ppc_q975", "observed_inside_95_interval",
    "ppc_hdi_low", "ppc_hdi_high", "observed_inside_hdi"
  )]
  print(show, row.names = FALSE)

  n_tot <- nrow(ppc_labeled)
  n_q <- sum(ppc_labeled$observed_inside_95_interval)
  n_h <- sum(ppc_labeled$observed_inside_hdi)
  cat("\nInside equal-tailed 95% PPC interval:", n_q, "/", n_tot, "\n")
  cat("Inside 95% empirical HDI (PPC):", n_h, "/", n_tot, "\n")
}

missing_cols <- setdiff(c(stats_cols, param_cols), names(ref))
if (length(missing_cols) > 0) {
  stop("Missing columns in reference table: ", paste(missing_cols, collapse = ", "))
}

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

target <- as.numeric(obs[stats_cols])

id_cols <- c("ref_row_id", "sim_id", "global_sim_id", "seed")
abc_df <- ref %>%
  mutate(ref_row_id = row_number()) %>%
  dplyr::select(all_of(id_cols), all_of(stats_cols), all_of(param_cols)) %>%
  drop_na()

cat("Reference:", ref_path, "| rows for ABC:", nrow(abc_df), "\n")
cat("ABC summary statistics (n=", length(stats_cols), "): per-condition means only\n", sep = "")

sumstat_raw <- as.matrix(abc_df[, stats_cols])
param_mat <- as.matrix(abc_df[, param_cols])
colnames(param_mat) <- param_cols

stat_mean <- colMeans(sumstat_raw)
stat_sd <- apply(sumstat_raw, 2, sd)
stat_sd[stat_sd == 0] <- 1
sumstat_z <- sweep(sweep(sumstat_raw, 2, stat_mean, "-"), 2, stat_sd, "/")
target_z <- (target - stat_mean) / stat_sd

run_rejection_abc <- function(tol_value) {
  fit <- abc(
    target = target_z,
    param = param_mat,
    sumstat = sumstat_z,
    tol = tol_value,
    method = "rejection"
  )
  draws <- as.data.frame(fit$unadj.values)
  colnames(draws) <- param_cols

  # The accepted set is the one abc() actually used (fit$region), NOT a
  # manually recomputed Euclidean-distance ranking.  abc() normalises the
  # supplied summary statistics by their MAD and resolves ties with
  # cumsum(wt1) <= nacc, so the two rankings need not coincide.
  region <- as.logical(fit$region)
  if (length(region) != nrow(abc_df)) {
    stop("abc() region length does not match the reference table")
  }
  accept_idx <- which(region)
  if (length(accept_idx) != nrow(draws)) {
    stop("abc() region and fit$unadj.values disagree on the number of accepted draws")
  }
  if (!isTRUE(all.equal(
    as.matrix(draws), param_mat[accept_idx, , drop = FALSE],
    check.attributes = FALSE, tolerance = 0
  ))) {
    stop("fit$unadj.values does not correspond row-by-row to fit$region")
  }
  if (!isTRUE(all.equal(
    as.matrix(fit$ss), sumstat_z[accept_idx, , drop = FALSE],
    check.attributes = FALSE, tolerance = 0
  ))) {
    stop("fit$ss does not correspond row-by-row to fit$region")
  }

  # Explicit cross-check against the old manual-distance ranking (reported,
  # never used to select draws).
  dist <- sqrt(rowSums(sweep(sumstat_z, 2, target_z, "-")^2))
  n_accept <- ceiling(nrow(abc_df) * tol_value)
  manual_idx <- order(dist)[seq_len(n_accept)]
  n_manual_mismatch <- length(setdiff(manual_idx, accept_idx))

  accepted_stats <- abc_df[accept_idx, c("ref_row_id", stats_cols)]
  accepted_params <- abc_df[accept_idx, c("ref_row_id", param_cols)]
  posterior_summary <- data.frame(
    parameter = colnames(draws),
    post_mean = apply(draws, 2, mean, na.rm = TRUE),
    post_median = apply(draws, 2, median, na.rm = TRUE),
    post_q025 = apply(draws, 2, quantile, probs = 0.025, na.rm = TRUE),
    post_q975 = apply(draws, 2, quantile, probs = 0.975, na.rm = TRUE)
  ) %>%
    mutate(interval_width = post_q975 - post_q025, tol = tol_value)
  direction_checks <- data.frame(
    tol = tol_value,
    comparison = c(
      "weight_follower_ftl > weight_leader_ftl",
      "anti_omega < 1",
      "p_anchor_follow > p_anchor_pair"
    ),
    proportion = c(
      mean(draws$weight_follower_ftl > draws$weight_leader_ftl, na.rm = TRUE),
      mean(draws$anti_omega < 1, na.rm = TRUE),
      mean(draws$p_anchor_follow > draws$p_anchor_pair, na.rm = TRUE)
    ),
    stringsAsFactors = FALSE
  )
  tol_row <- data.frame(
    tol = tol_value,
    n_total = nrow(sumstat_z),
    n_accept = nrow(draws),
    accept_rate = nrow(draws) / nrow(sumstat_z)
  )
  list(
    fit = fit, draws = draws,
    accept_idx = accept_idx, manual_idx = manual_idx,
    n_manual_mismatch = n_manual_mismatch,
    accepted_stats = accepted_stats, accepted_params = accepted_params,
    posterior_summary = posterior_summary,
    direction_checks = direction_checks, tol_row = tol_row
  )
}

main_tol <- as.numeric(Sys.getenv("ABC_TOL", unset = "0.05"))
if (!is.finite(main_tol) || main_tol <= 0 || main_tol > 1) {
  stop("ABC_TOL must be in (0, 1]; got: ", Sys.getenv("ABC_TOL", unset = ""))
}
cat("Main rejection ABC tolerance (ABC_TOL):", main_tol, "\n")
main_res <- run_rejection_abc(main_tol)
tol_res <- lapply(c(0.1, 0.2, 0.3), run_rejection_abc)

post_draws <- main_res$draws %>%
  mutate(
    delta_wf_wl_ftl = weight_follower_ftl - weight_leader_ftl
  )

# --- 1. Export the 150 accepted posterior draws from fit$unadj.values ------
cat("\n=== Accepted posterior draws: abc() region vs manual distance ranking ===\n")
cat("abc() accepted rows (fit$region) :", length(main_res$accept_idx), "\n")
cat("fit$unadj.values rows            :", nrow(main_res$draws), "\n")
cat("Manual Euclidean top-N differs on:", main_res$n_manual_mismatch, "rows\n")
if (main_res$n_manual_mismatch > 0) {
  cat("  accepted by abc() only :",
      paste(setdiff(main_res$accept_idx, main_res$manual_idx), collapse = ", "), "\n")
  cat("  manual ranking only    :",
      paste(setdiff(main_res$manual_idx, main_res$accept_idx), collapse = ", "), "\n")
  cat("  Reason: abc() normalises summary statistics by MAD and resolves\n")
  cat("  distance ties with cumsum(wt1) <= nacc; the sets are NOT identical.\n")
}
cat("=> All downstream PPC work uses fit$unadj.values / fit$region.\n")

accepted_draws <- data.frame(
  draw_id = seq_len(nrow(main_res$draws)),
  original_ref_row_id = as.integer(main_res$accept_idx),
  original_sim_id = abc_df$global_sim_id[main_res$accept_idx],
  original_ref_sim_id = abc_df$sim_id[main_res$accept_idx],
  original_seed = abc_df$seed[main_res$accept_idx],
  abc_distance = as.numeric(main_res$fit$dist[main_res$accept_idx]),
  stringsAsFactors = FALSE
)
for (p in param_cols) accepted_draws[[p]] <- as.numeric(main_res$draws[[p]])
draws_path <- file.path(script_dir, "model5_accepted_posterior_draws.csv")
write_csv(accepted_draws, draws_path)
cat("Wrote", nrow(accepted_draws), "accepted draws + original simulation IDs:", draws_path, "\n")

# PPC_EXPORT_ONLY=1 is the first step of a full simulation reproduction:
# export the accepted draws, then run run_model5_posterior_predictive.py,
# then re-run this script without the flag to build figures and intervals.
if (identical(Sys.getenv("PPC_EXPORT_ONLY", unset = "0"), "1")) {
  cat("PPC_EXPORT_ONLY=1: draws exported; skipping figures/PPC analysis.\n")
  quit(save = "no", status = 0)
}

# --- 2. Load the independent posterior predictive re-simulations ----------
ppc_sim_path <- file.path(script_dir, "model5_posterior_predictive_summary.csv")
if (!file.exists(ppc_sim_path)) {
  stop(
    "Missing independent posterior predictive simulations: ", ppc_sim_path,
    "\nRun: python3 04_Posterior_check/run_model5_posterior_predictive.py",
    call. = FALSE
  )
}
ppc_sim <- read_csv(ppc_sim_path, show_col_types = FALSE) %>% arrange(draw_id)
missing_ppc <- setdiff(c("draw_id", param_cols, stats_cols), names(ppc_sim))
if (length(missing_ppc) > 0) {
  stop("PPC summary CSV missing columns: ", paste(missing_ppc, collapse = ", "))
}
if (nrow(ppc_sim) != 150L || !setequal(ppc_sim$draw_id, accepted_draws$draw_id)) {
  stop("PPC summary CSV must contain exactly the 150 accepted draw_id values")
}
param_diff <- max(abs(
  as.matrix(ppc_sim[, param_cols, drop = FALSE]) -
    as.matrix(accepted_draws[, param_cols, drop = FALSE])
))
if (!is.finite(param_diff) || param_diff > 1e-9) {
  stop("PPC simulation parameters differ from the accepted posterior draws: ", param_diff)
}
cat("\nPPC data source: independent posterior predictive re-simulations\n")
cat("  ", ppc_sim_path, "\n", sep = "")
cat("  150 draws x 5 conditions x 29 pairs = 21,750 simulated pairs; new seeds only.\n")
cat("  Parameters unchanged (max |PPC - accepted| = ", format(param_diff, digits = 3), ").\n", sep = "")

ppc_stats <- ppc_sim %>% dplyr::select(draw_id, all_of(stats_cols))

ppc_summary <- lapply(stats_cols, function(s) {
  x <- ppc_stats[[s]]
  obs_val <- unname(obs[s])
  qlo <- as.numeric(quantile(x, (1 - ppc_cred_mass) / 2, na.rm = TRUE))
  qhi <- as.numeric(quantile(x, 1 - (1 - ppc_cred_mass) / 2, na.rm = TRUE))
  hdi <- empirical_hdi(x, cred_mass = ppc_cred_mass)
  data.frame(
    statistic = s, observed = obs_val,
    ppc_mean = mean(x, na.rm = TRUE),
    ppc_median = median(x, na.rm = TRUE),
    ppc_q025 = qlo,
    ppc_q975 = qhi,
    observed_inside_95_interval = obs_val >= qlo && obs_val <= qhi,
    ppc_hdi_low = hdi[["low"]],
    ppc_hdi_high = hdi[["high"]],
    observed_inside_hdi = obs_val >= hdi[["low"]] && obs_val <= hdi[["high"]],
    stringsAsFactors = FALSE
  )
}) %>% bind_rows()

ppc_labeled <- format_ppc_table(ppc_summary)

# Persist the 10-statistic predictive-interval / coverage table (item 5).
ppc_fit_out <- ppc_summary[, c(
  "statistic", "observed", "ppc_mean", "ppc_median",
  "ppc_q025", "ppc_q975", "observed_inside_95_interval",
  "ppc_hdi_low", "ppc_hdi_high", "observed_inside_hdi"
)] %>%
  mutate(
    observed_minus_ppc_mean = observed - ppc_mean,
    observed_minus_ppc_median = observed - ppc_median,
    abs_diff_from_ppc_mean = abs(observed - ppc_mean)
  ) %>%
  arrange(match(statistic, ppc_display_order))
fit_path <- file.path(script_dir, "model5_posterior_predictive_fit.csv")
write_csv(ppc_fit_out, fit_path)
cat("Wrote posterior predictive fit table:", fit_path, "\n")

fig_dir <- file.path(out_dir, "figures")
cat("Figure output:", fig_dir, "\n")
cat("Accepted at tol=", main_tol, ":", nrow(post_draws), "\n")
print_ppc_console(ppc_labeled, main_tol, nrow(post_draws), length(stats_cols))

cat("\nTolerance sensitivity (console only):\n")
print(bind_rows(lapply(tol_res, `[[`, "tol_row")), row.names = FALSE)
cat("\nDirection checks at main tolerance:\n")
print(main_res$direction_checks, row.names = FALSE)

source(file.path(script_dir, "make_figure_model5_posterior.R"), local = FALSE)
plot_model5_posterior(main_res$posterior_summary, main_tol, fig_dir)
cat("  fig_model5_posterior.{png,pdf}\n")

source(file.path(script_dir, "make_figure_model5_ppc_2d.R"), local = FALSE)
plot_model5_ppc_2d(ppc_stats, obs, main_tol, fig_dir)
cat("  fig_model5_ppc_2d.{png,pdf}\n")
cat("  captions_model5.txt\n")
