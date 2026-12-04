# Shared dyad summary helpers (sourced by prior/simulation drivers; no side effects).

`%||%` <- function(x, y) if (is.null(x)) y else x

is_stay <- function(x) {
  is.na(x) | x %in% c("<PASS>", "PASS", "stay", "STAY", "")
}

json_events_to_df <- function(events, speaker_label) {
  if (length(events) == 0) {
    return(tibble::tibble(
      turn = numeric(0), speaker = character(0), animal_fixed = character(0),
      category_fixed = character(0), latency_turns = numeric(0), moved = integer(0),
      anchor_accepted = numeric(0), retrieval_accepted = numeric(0)
    ))
  }
  tibble::tibble(
    turn = vapply(events, function(x) x$event %||% NA_real_, numeric(1)),
    speaker = speaker_label,
    animal_fixed = vapply(events, function(x) x$token %||% NA_character_, character(1)),
    category_fixed = vapply(events, function(x) x$category %||% NA_character_, character(1)),
    latency_turns = vapply(events, function(x) x$latency_turns %||% NA_real_, numeric(1)),
    moved = 1L,
    anchor_accepted = vapply(events, function(x) x$social_accepted %||% NA_real_, numeric(1)),
    retrieval_accepted = vapply(events, function(x) x$retrieval_accepted %||% NA_real_, numeric(1))
  )
}

others_last_spoken_cat <- function(turn, speaker, cat, moved) {
  ord <- order(turn, speaker)
  turn <- turn[ord]; speaker <- speaker[ord]; cat <- cat[ord]; moved <- moved[ord]
  sp <- sort(unique(speaker)); stopifnot(length(sp) == 2)
  A <- sp[1]; B <- sp[2]
  lastA <- NA_character_; lastB <- NA_character_
  out <- rep(NA_character_, length(cat))
  for (i in seq_along(cat)) {
    out[i] <- if (speaker[i] == A) lastB else lastA
    if (!is.na(moved[i]) && moved[i] == 1 && !is_stay(cat[i])) {
      if (speaker[i] == A) lastA <- cat[i] else lastB <- cat[i]
    }
  }
  out_back <- rep(NA_character_, length(out)); out_back[ord] <- out; out_back
}

individ_transition_spoken <- function(turn, speaker, cat, moved) {
  ord <- order(turn, speaker)
  turn <- turn[ord]; speaker <- speaker[ord]; cat <- cat[ord]; moved <- moved[ord]
  last <- list(); out <- rep(0L, length(cat))
  for (i in seq_along(cat)) {
    sp <- speaker[i]
    prev <- if (!is.null(last[[sp]])) last[[sp]] else NA_character_
    if (!is.na(moved[i]) && moved[i] == 1 && !is_stay(cat[i])) {
      out[i] <- ifelse(is.na(prev), 0L, as.integer(cat[i] != prev))
      last[[sp]] <- cat[i]
    } else out[i] <- 0L
  }
  out_back <- rep(0L, length(out)); out_back[ord] <- out; out_back
}

transition_baseline_spoken <- function(cat, trans, speaker) {
  sp <- sort(unique(speaker)); stopifnot(length(sp) == 2)
  A <- sp[1]; B <- sp[2]
  catsA <- cat[speaker == A & !is_stay(cat)]
  catsB <- cat[speaker == B & !is_stay(cat)]
  p_in <- function(x, vec) { if (length(vec) == 0) return(NA_real_); mean(vec == x) }
  out <- rep(0, length(cat))
  for (i in seq_along(cat)) {
    if (trans[i] == 1 && !is_stay(cat[i])) {
      if (speaker[i] == A) out[i] <- p_in(cat[i], catsB) else out[i] <- p_in(cat[i], catsA)
    }
  }
  out
}

summarize_pair_detail <- function(x, latency_cap = 1000) {
  dA <- json_events_to_df(x$events_A %||% list(), "A")
  dB <- json_events_to_df(x$events_B %||% list(), "B")
  d_full <- dplyr::bind_rows(dA, dB) %>% dplyr::arrange(turn, speaker)
  d_spoken <- d_full %>%
    dplyr::filter(moved == 1, !is_stay(animal_fixed), !is_stay(category_fixed)) %>%
    dplyr::mutate(
      latency_turns = dplyr::coalesce(as.numeric(latency_turns), 0),
      cum_latency = cumsum(latency_turns)
    )
  truncated <- nrow(d_spoken) > 0 && any(d_spoken$cum_latency > latency_cap)
  d_tr <- d_spoken %>% dplyr::filter(cum_latency <= latency_cap)
  n_unique <- if (nrow(d_tr) > 0) dplyr::n_distinct(d_tr$animal_fixed) else 0L
  fop_mean <- NA_real_
  if (nrow(d_tr) > 0 && length(unique(d_tr$speaker)) == 2) {
    dd <- d_tr
    dd$individ_trans <- individ_transition_spoken(dd$turn, dd$speaker, dd$category_fixed, dd$moved)
    dd$partner_last <- others_last_spoken_cat(dd$turn, dd$speaker, dd$category_fixed, dd$moved)
    dd$trans_same <- ifelse(
      dd$individ_trans == 1 & !is.na(dd$partner_last) & !is_stay(dd$category_fixed) &
        dd$category_fixed == dd$partner_last, 1L, 0L
    )
    dd$Eprob <- transition_baseline_spoken(dd$category_fixed, dd$individ_trans, dd$speaker)
    fop_by_sp <- dd %>%
      dplyr::group_by(speaker) %>%
      dplyr::summarise(
        T = sum(individ_trans, na.rm = TRUE),
        T_same = sum(trans_same, na.rm = TRUE),
        E = sum(Eprob, na.rm = TRUE),
        FOP = ifelse(T > 0, (T_same - E) / T, NA_real_),
        .groups = "drop"
      )
    fop_mean <- mean(fop_by_sp$FOP, na.rm = TRUE)
  }
  list(
    truncated = as.logical(truncated),
    n_turns = nrow(d_tr),
    n_unique = as.numeric(n_unique),
    FOP_mean = as.numeric(fop_mean)
  )
}

safe_mean <- function(x) {
  vals <- suppressWarnings(as.numeric(x)); vals <- vals[is.finite(vals)]
  if (!length(vals)) return(NA_real_); mean(vals)
}

safe_sd <- function(x) {
  vals <- suppressWarnings(as.numeric(x)); vals <- vals[is.finite(vals)]
  if (length(vals) < 2) return(NA_real_); sd(vals)
}

group_order <- c(
  "individual", "pair", "not_follow", "follow", "follow_the_leader"
)
