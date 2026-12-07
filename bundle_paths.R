#!/usr/bin/env Rscript
# Resolve the Social_LLM_MH repository root.
resolve_bundle_root <- function() {
  args_all <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args_all, value = TRUE)
  script_dir <- if (length(file_arg)) {
    dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
  } else {
    normalizePath(".", mustWork = FALSE)
  }
  is_bundle_root <- function(dir) {
    dir.exists(file.path(dir, "02_simulated_data")) &&
      dir.exists(file.path(dir, "01_probe_assets"))
  }
  if (is_bundle_root(script_dir)) {
    return(script_dir)
  }
  parent_dir <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
  if (is_bundle_root(parent_dir)) {
    return(parent_dir)
  }
  stop(
    "Cannot locate bundle root from ", script_dir,
    ". Expected sibling/parent containing 01_probe_assets/ and 02_simulated_data/."
  )
}
