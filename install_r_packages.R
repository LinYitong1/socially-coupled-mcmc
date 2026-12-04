#!/usr/bin/env Rscript
# Install and verify the R packages used by the reproduction workflow (run once).
# This script is also the first step of run_all.sh; it exits non-zero if any
# required package is missing after installation.

pkgs <- c("dplyr", "jsonlite", "readr", "tidyr", "ggplot2", "abc", "patchwork", "abcrf")

is_available <- function(p) {
  requireNamespace(p, quietly = TRUE)
}

missing_before <- pkgs[!vapply(pkgs, is_available, logical(1))]
if (length(missing_before) > 0) {
  cat("Installing missing R packages:", paste(missing_before, collapse = ", "), "\n")
  for (p in missing_before) {
    result <- tryCatch(
      {
        install.packages(p, repos = "https://cloud.r-project.org")
        NULL
      },
      error = function(e) conditionMessage(e)
    )
    if (!is.null(result)) {
      cat("install.packages() failed for", p, ":", result, "\n", file = stderr())
    }
  }
}

# Re-check every required dependency AFTER installation. requireNamespace()
# loads the namespace (and its dependencies), so this catches broken installs,
# unavailable archives and failed dependency chains, not just absent packages.
still_missing <- pkgs[!vapply(pkgs, is_available, logical(1))]
if (length(still_missing) > 0) {
  cat(
    "ERROR: required R package(s) unavailable after installation: ",
    paste(still_missing, collapse = ", "),
    "\nInstall them manually (e.g. install.packages('",
    still_missing[1], "')) and re-run.\n",
    sep = "", file = stderr()
  )
  quit(save = "no", status = 1L)
}

cat("OK:", paste(pkgs, collapse = ", "), "\n")
