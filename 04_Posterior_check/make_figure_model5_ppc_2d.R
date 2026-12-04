#!/usr/bin/env Rscript
# Model 5 two-dimensional PPC (Pr(Follow) vs unique items). Called from Model5_rejection_abc.R.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

plot_model5_ppc_2d <- function(accepted_stats, observed, abc_tol, fig_dir) {
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

  accepted <- accepted_stats
  WIDTH_IN <- 7.0
  HEIGHT_IN <- 4.8
  DPI <- 300
  BASE_SIZE <- 9
  COL_LM <- "grey30"
  COL_LM_FILL <- "grey82"

  condition_levels <- c(
    "Nominal", "Interactive", "Follow", "Follow the Leader", "Not Follow"
  )

  condition_cols <- c(
    "Nominal" = "#4D4D4D",
    "Interactive" = "#E69F00",
    "Follow" = "#56B4E9",
    "Follow the Leader" = "#009E73",
    "Not Follow" = "#CC79A7"
  )

  condition_map <- tibble(
    condition = condition_levels,
    unique_col = c(
      "individual_n_unique_mean",
      "pair_n_unique_mean",
      "follow_n_unique_mean",
      "follow_the_leader_n_unique_mean",
      "not_follow_n_unique_mean"
    ),
    fop_col = c(
      "individual_FOP_mean",
      "pair_FOP_mean",
      "follow_FOP_mean",
      "follow_the_leader_FOP_mean",
      "not_follow_FOP_mean"
    )
  )

  human_means <- condition_map %>%
    mutate(
      condition = factor(condition, levels = condition_levels),
      unique_items = unname(observed[unique_col]),
      pr_follow = unname(observed[fop_col])
    )

  legend_order <- human_means %>%
    arrange(desc(unique_items)) %>%
    pull(condition) %>%
    as.character()

  path_df <- human_means %>% arrange(desc(unique_items))

  accepted_cloud <- do.call(
    rbind,
    lapply(seq_len(nrow(condition_map)), function(i) {
      tibble(
        condition = factor(condition_map$condition[i], levels = condition_levels),
        unique_items = accepted[[condition_map$unique_col[i]]],
        pr_follow = accepted[[condition_map$fop_col[i]]]
      )
    })
  )

  style <- tolower(Sys.getenv("PPC_2D_STYLE", unset = "regression"))
  show_boxes <- identical(Sys.getenv("PPC_2D_SHOW_BOXES", unset = "0"), "1")
  show_human <- !identical(Sys.getenv("PPC_2D_SHOW_HUMAN", unset = "1"), "0")
  n_accepted <- nrow(accepted)

  theme_journal <- function(base_size = BASE_SIZE) {
    theme_classic(base_size = base_size) +
      theme(
        plot.title = element_blank(),
        plot.subtitle = element_blank(),
        plot.caption = element_blank(),
        plot.margin = margin(4, 6, 2, 4),
        axis.title = element_text(size = base_size),
        axis.text = element_text(size = base_size - 0.5, colour = "black"),
        axis.line = element_line(linewidth = 0.35, colour = "black"),
        axis.ticks = element_line(linewidth = 0.35, colour = "black"),
        legend.position = "bottom",
        legend.title = element_blank(),
        legend.text = element_text(size = base_size - 0.5),
        legend.key.width = unit(0.5, "cm"),
        legend.key.height = unit(0.5, "cm"),
        legend.box.spacing = unit(0.12, "cm"),
        legend.background = element_blank(),
        legend.box.background = element_blank()
      )
  }

  save_figure <- function(plot, stem, width_in, height_in) {
    ggsave(
      file.path(fig_dir, paste0(stem, ".png")),
      plot, width = width_in, height = height_in, dpi = DPI, bg = "white"
    )
    ggsave(
      file.path(fig_dir, paste0(stem, ".pdf")),
      plot, width = width_in, height = height_in, bg = "white"
    )
  }

  if (show_boxes) {
    warning("PPC_2D_SHOW_BOXES=1 requires 1D PPC intervals; interval boxes are not drawn.")
  }

  p_ppc_2d <- ggplot() +
    # geom_smooth(method = "lm", se = TRUE, level = 0.95) draws the 95%
    # CONFIDENCE INTERVAL around the fitted regression line (frequentist
    # uncertainty of the OLS fit), not a Bayesian credible interval.
    geom_smooth(
      data = accepted_cloud,
      aes(x = pr_follow, y = unique_items),
      method = "lm",
      formula = y ~ x,
      se = TRUE,
      level = 0.95,
      linewidth = 0.55,
      colour = COL_LM,
      fill = COL_LM_FILL,
      alpha = 0.35,
      inherit.aes = FALSE
    ) +
    geom_point(
      data = accepted_cloud,
      aes(x = pr_follow, y = unique_items, colour = condition),
      size = 1.35,
      alpha = 0.55,
      stroke = 0
    )

  if (style == "path") {
    p_ppc_2d <- p_ppc_2d +
      geom_path(
        data = path_df,
        aes(x = pr_follow, y = unique_items),
        colour = "grey40",
        linewidth = 0.45,
        inherit.aes = FALSE
      )
  }

  if (show_human) {
    p_ppc_2d <- p_ppc_2d +
      geom_point(
        data = human_means,
        aes(x = pr_follow, y = unique_items, colour = condition),
        shape = 16,
        size = 2.8,
        stroke = 0.35
      )
  }

  p_ppc_2d <- p_ppc_2d +
    scale_colour_manual(
      values = condition_cols,
      breaks = legend_order,
      guide = guide_legend(
        override.aes = list(size = 2.8, alpha = 1, stroke = 0),
        nrow = 1,
        byrow = TRUE,
        keywidth = unit(0.45, "cm"),
        keyheight = unit(0.45, "cm")
      )
    ) +
    labs(
      x = "Pr(Follow)",
      y = "Unique items per pair"
    ) +
    coord_cartesian(
      xlim = c(
        min(c(accepted_cloud$pr_follow, human_means$pr_follow), na.rm = TRUE) - 0.025,
        max(c(accepted_cloud$pr_follow, human_means$pr_follow), na.rm = TRUE) + 0.025
      ),
      ylim = c(
        0,
        max(c(accepted_cloud$unique_items, human_means$unique_items), na.rm = TRUE) * 1.06
      ),
      expand = FALSE,
      clip = "on"
    ) +
    theme_journal() +
    theme(
      legend.direction = "horizontal",
      legend.box = "horizontal",
      legend.position = "bottom",
      legend.margin = margin(t = 4)
    )

  save_figure(p_ppc_2d, "fig_model5_ppc_2d", WIDTH_IN, HEIGHT_IN)

  caption_2d <- sprintf(
    paste0(
      "Two-dimensional posterior predictive check for Model~5 (ABC rejection, ",
      "tolerance %.2f, %d accepted posterior draws). Each accepted draw was ",
      "independently re-simulated over all five conditions with a new random seed, ",
      "29 pairs per condition, giving 21,750 simulated pairs in total. ",
      "Each small point is one re-simulated experiment for one condition ",
      "(five conditions per accepted draw), coloured by condition; ",
      "legend order follows Experiments 1 and 2 unique items from high to low. ",
      "The grey line is an ordinary least squares regression fitted across all ",
      "re-simulated points (combined analysis); the shaded band is the 95%% ",
      "confidence interval around that fitted regression line, NOT a credible ",
      "interval. The 95%% posterior predictive interval for each of the ten ",
      "condition-level summary statistics is reported in ",
      "model5_posterior_predictive_fit.csv; the shaded band is not that ",
      "interval. Larger filled circles are Experiments 1 and 2 condition means. ",
      "Pr(Follow) is the dyadic FOP statistic. Main-text Figure~7; the same ",
      "posterior predictive distribution is tabulated in the Supplementary Materials."
    ),
    abc_tol,
    n_accepted
  )

  caption_main <- file.path(fig_dir, "captions_model5.txt")
  caption_block <- c(
    "=== Figure: Model 5 PPC 2D (fig_model5_ppc_2d) ===",
    caption_2d,
    ""
  )
  if (file.exists(caption_main)) {
    existing <- readLines(caption_main, warn = FALSE)
    idx <- which(grepl("^=== Figure: Model 5 PPC 2D", existing))
    if (length(idx)) {
      end_idx <- which(grepl("^=== Figure", existing) & seq_along(existing) > idx[1])
      end_idx <- if (length(end_idx)) end_idx[1] - 1 else length(existing)
      existing <- existing[-(idx[1]:end_idx)]
    }
    writeLines(c(existing, caption_block), caption_main)
  } else {
    writeLines(caption_block, caption_main)
  }

  invisible(fig_dir)
}

if (sys.nframe() == 0) {
  stop(
    "Run Model5_rejection_abc.R to generate figures ",
    "(outputs only under 04_Posterior_check/abc_ppc/figures/).",
    call. = FALSE
  )
}
