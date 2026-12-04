#!/usr/bin/env Rscript
# Journal bar chart: ABC-RF model comparison (training vote share + human allocation).
#
# Usage (bundle root):
#   Rscript 03_Model_Compare/make_figure_nested_abcrf_weights.R
#
# Outputs:
#   03_Model_Compare/abcrf_model_compare/figures/fig_nested_model_weights.{png,pdf}
#   03_Model_Compare/abcrf_model_compare/figures/captions_nested_abcrf.txt

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
} else {
  normalizePath(".", mustWork = FALSE)
}

in_dir <- file.path(script_dir, "abcrf_model_compare")
fig_dir <- file.path(in_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

vote_wide <- read_csv(file.path(in_dir, "abcrf_vote_weights.csv"), show_col_types = FALSE)
pred <- read_csv(file.path(in_dir, "abcrf_human_classification.csv"), show_col_types = FALSE)

model_levels <- c(
  "model1_baseline_sampling",
  "model2_social_influence_sampling",
  "model3_instruction_insensitive_social_anchor_sampling",
  "model4_instruction_sensitive_shared_T_wide",
  "model5_instruction_sensitive_per_condition_T_wide"
)

model_labels <- c(
  "model1_baseline_sampling" = "Model 1",
  "model2_social_influence_sampling" = "Model 2",
  "model3_instruction_insensitive_social_anchor_sampling" = "Model 3",
  "model4_instruction_sensitive_shared_T_wide" = "Model 4",
  "model5_instruction_sensitive_per_condition_T_wide" = "Model 5"
)

model_cols <- c(
  "Model 1" = "#4D4D4D",
  "Model 2" = "#E69F00",
  "Model 3" = "#56B4E9",
  "Model 4" = "#0072B2",
  "Model 5" = "#009E73"
)

train_df <- vote_wide %>%
  pivot_longer(everything(), names_to = "model_code", values_to = "prob") %>%
  mutate(
    model = factor(model_labels[model_code], levels = model_labels[model_levels]),
    panel = "Training vote share\n(1,720 balanced prior simulations)"
  )

map_label <- model_labels[pred$map_model[1]]
map_prob <- pred$post_prob_allocated[1]

theme_journal <- function(base_size = 9) {
  theme_classic(base_size = base_size) +
    theme(
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      plot.caption = element_blank(),
      plot.margin = margin(6, 8, 4, 6),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.5, colour = "black"),
      axis.text.x = element_text(angle = 0, hjust = 0.5),
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      legend.position = "none"
    )
}

p_train <- ggplot(train_df, aes(x = model, y = prob, fill = model)) +
  geom_col(width = 0.62, colour = "grey25", linewidth = 0.25) +
  geom_text(
    aes(label = ifelse(prob > 0, sprintf("%.1f%%", 100 * prob), "")),
    vjust = -0.35,
    size = 2.8
  ) +
  scale_fill_manual(values = model_cols) +
  scale_y_continuous(
    labels = function(x) paste0(100 * x, "%"),
    limits = c(0, 1),
    expand = expansion(mult = c(0, 0.08))
  ) +
  labs(
    x = NULL,
    y = "ABC-RF vote share",
    title = "A"
  ) +
  theme_journal() +
  theme(plot.tag = element_text(face = "bold", size = 10))

caption_text <- sprintf(
  paste0(
    "Approximate Bayesian computation with random forests (ABC-RF; 1,000 trees) for nested model comparison. ",
    "Bars show the proportion of trees assigning each prior simulation to Models 1--5 ",
    "(balanced training set: 344 simulations per model from the moderate-prior reference table). ",
    "Human Experiments 1 and 2 summary statistics (ten condition-level means) were classified with highest ",
    "posterior support for %s (allocated posterior probability %.2f)."
  ),
  map_label,
  map_prob
)

results_paragraph <- sprintf(
  paste0(
    "We compared five nested implementations of the Metropolis--Hastings account using ",
    "simulation-based approximate Bayes (ABC-RF). Each model was represented by 344 prior ",
    "parameter sets drawn from moderate uniform priors (1,720 simulations in the balanced ",
    "training set). Summary statistics were the same ten condition-level means used in ",
    "the main analysis (unique items per pair and Pr(Follow) in each condition of ",
    "Experiments 1 and 2). Random-forest vote shares are shown in the figure. For the observed data, ",
    "ABC-RF allocated the highest posterior probability to %s (%.2f)."
  ),
  map_label,
  map_prob
)

WIDTH_IN <- 5.2
HEIGHT_IN <- 3.6
DPI <- 300

ggsave(
  file.path(fig_dir, "fig_nested_model_weights.png"),
  p_train,
  width = WIDTH_IN,
  height = HEIGHT_IN,
  dpi = DPI,
  bg = "white"
)
ggsave(
  file.path(fig_dir, "fig_nested_model_weights.pdf"),
  p_train,
  width = WIDTH_IN,
  height = HEIGHT_IN,
  bg = "white"
)

writeLines(
  c(
    "=== Figure: Nested Models M1-M5 ABC-RF (fig_nested_model_weights) ===",
    caption_text,
    "",
    "=== Results paragraph (model comparison) ===",
    results_paragraph,
    ""
  ),
  file.path(fig_dir, "captions_nested_abcrf.txt")
)

cat("Figure written to:", fig_dir, "\n")
cat("  fig_nested_model_weights.{png,pdf}\n")
cat("  captions_nested_abcrf.txt\n")
cat("\n--- Results paragraph ---\n\n")
cat(results_paragraph, "\n")
