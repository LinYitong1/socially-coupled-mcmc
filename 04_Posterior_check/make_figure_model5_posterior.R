#!/usr/bin/env Rscript
# Model 5 posterior forest figure (2x2 panels). Called from Model5_rejection_abc.R.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
if (!requireNamespace("patchwork", quietly = TRUE)) {
  stop("Install package 'patchwork': install.packages('patchwork')")
}
library(patchwork)

plot_model5_posterior <- function(posterior_summary, abc_tol, fig_dir) {
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

  post <- posterior_summary
  WIDTH_IN <- 7.0
  DPI <- 300
  COL_INSIDE <- "#2166AC"

  theme_journal <- function(base_size = 9) {
    theme_classic(base_size = base_size) +
      theme(
        plot.title = element_blank(),
        plot.subtitle = element_blank(),
        plot.caption = element_blank(),
        plot.tag = element_text(face = "bold", size = base_size + 2),
        plot.tag.position = c(0.02, 0.98),
        plot.margin = margin(4, 6, 4, 4),
        axis.title = element_text(size = base_size),
        axis.text = element_text(size = base_size - 0.5, colour = "black"),
        axis.line = element_line(linewidth = 0.35, colour = "black"),
        axis.ticks = element_line(linewidth = 0.35, colour = "black")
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

  prior_ranges <- tibble(
    parameter = c(
      "sigma_global", "p_global",
      "T_individual", "T_pair", "T_not_follow", "T_follow", "T_ftl",
      "p_anchor_pair", "p_anchor_not_follow", "p_anchor_follow", "p_anchor_ftl",
      "w_base", "anti_omega",
      "weight_follower_follow", "weight_follower_ftl", "weight_leader_ftl"
    ),
    prior_min = c(
      0.28, 0.40,
      3.48, 2.06, 4.30, 1.67, 1.93,
      0.50, 0.50, 0.87, 0.45,
      9.2, 0.40,
      22, 19, 9
    ),
    prior_max = c(
      0.36, 0.50,
      3.72, 2.34, 4.70, 1.77, 2.07,
      0.60, 0.60, 0.93, 0.55,
      10.4, 0.50,
      26, 23, 11
    ),
    scale_panel = c(
      rep("Global", 2),
      rep("T", 5),
      rep("p_anchor", 4),
      rep("weight", 5)
    )
  )

  panel_levels <- c("Global", "T", "p_anchor", "weight")
  panel_tags <- c("A", "B", "C", "D")

  param_labels <- c(
    sigma_global = "Global sigma",
    p_global = "Global p",
    T_individual = "T, Nominal",
    T_pair = "T, Interactive",
    T_not_follow = "T, Not Follow",
    T_follow = "T, Follow",
    T_ftl = "T, Follow the Leader",
    w_base = "w, Interactive",
    anti_omega = "w, Not Follow",
    p_anchor_pair = "p_anchor, Interactive",
    p_anchor_not_follow = "p_anchor, Not Follow",
    p_anchor_follow = "p_anchor, Follow",
    p_anchor_ftl = "p_anchor, Follow the Leader",
    weight_follower_follow = "w follower, Follow",
    weight_follower_ftl = "w follower, Follow the Leader",
    weight_leader_ftl = "w leader, Follow the Leader"
  )

  forest_df <- post %>%
    filter(parameter != "weight_leader_follow") %>%
    inner_join(prior_ranges, by = "parameter") %>%
    mutate(
      scale_panel = factor(scale_panel, levels = panel_levels),
      row_order = match(parameter, prior_ranges$parameter),
      y = factor(parameter, levels = rev(prior_ranges$parameter))
    ) %>%
    arrange(row_order)

  plot_forest_panel <- function(df, tag, xlab = "Value") {
    ggplot(df, aes(x = post_median, y = y)) +
      geom_segment(
        aes(x = prior_min, xend = prior_max, y = y, yend = y),
        linewidth = 6,
        colour = "grey90",
        lineend = "butt"
      ) +
      geom_errorbar(
        aes(xmin = post_q025, xmax = post_q975, y = y),
        orientation = "y",
        width = 0.16,
        linewidth = 0.55,
        colour = COL_INSIDE
      ) +
      geom_point(size = 2, colour = COL_INSIDE) +
      scale_y_discrete(labels = param_labels) +
      labs(x = xlab, y = NULL, tag = tag) +
      theme_journal() +
      theme(axis.text.y = element_text(size = 7.5))
  }

  forest_panels <- lapply(seq_along(panel_levels), function(i) {
    nm <- panel_levels[i]
    plot_forest_panel(
      forest_df %>% filter(scale_panel == nm),
      tag = panel_tags[i]
    )
  })

  p_forest <- (forest_panels[[1]] | forest_panels[[2]]) /
    (forest_panels[[3]] | forest_panels[[4]]) +
    plot_layout(
      widths = c(0.85, 1.15),
      heights = c(0.55, 1)
    ) &
    theme(plot.margin = margin(2, 4, 2, 2))

  save_figure(p_forest, "fig_model5_posterior", WIDTH_IN, 6.8)

  caption_post <- sprintf(
    paste0(
      "Approximate posterior distributions for identifiable Model~5 parameters ",
      "(ABC rejection, tolerance %.2f). "
    ),
    abc_tol
  )
  caption_post <- paste0(
    caption_post,
    "Supplementary Materials figure (approximate posterior of the accepted ",
    "Model~5 parameter draws; unchanged by the independent PPC re-simulation). ",
    "(A) Global retrieval parameters. (B) Softmax temperatures T by condition. ",
    "(C) Instruction anchoring probabilities p_anchor by condition. (D) Social weights ",
    "(w; role-specific follower and leader weights in Follow-the-Leader). ",
    "The leader weight in the Follow condition was omitted because it is not identified in the simulator. ",
    "Grey bars show uniform prior support; blue points and bars show posterior medians and 2.5--97.5% quantiles."
  )

  caption_main <- file.path(fig_dir, "captions_model5.txt")
  posterior_block <- c(
    "=== Figure: Model 5 posterior (fig_model5_posterior) ===",
    caption_post,
    ""
  )
  if (file.exists(caption_main)) {
    existing <- readLines(caption_main, warn = FALSE)
    idx <- which(grepl("^=== Figure: Model 5 posterior", existing))
    if (length(idx)) {
      end_idx <- which(grepl("^=== Figure", existing) & seq_along(existing) > idx[1])
      end_idx <- if (length(end_idx)) end_idx[1] - 1 else length(existing)
      existing <- existing[-(idx[1]:end_idx)]
    }
    idx_1d <- which(grepl("^=== Figure: Model 5 PPC 1D", existing))
    if (length(idx_1d)) {
      end_1d <- which(grepl("^=== Figure", existing) & seq_along(existing) > idx_1d[1])
      end_1d <- if (length(end_1d)) end_1d[1] - 1 else length(existing)
      existing <- existing[-(idx_1d[1]:end_1d)]
    }
    writeLines(c(posterior_block, existing), caption_main)
  } else {
    writeLines(posterior_block, caption_main)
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
