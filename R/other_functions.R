compute_map <- function(
    data, formula, term,
    channel_col = "Channel", time_col = "Time",
    channels = NULL, times = NULL, metric = c("t", "p")
) {
  stopifnot(
    inherits(formula, "formula"),
    is.character(term),
    length(term) == 1L,
    !is.na(term),
    all(c(channel_col, time_col) %in% names(data)),
    channel_col != time_col,!anyNA(data[c(channel_col, time_col)])
  )
  
  metric <- match.arg(metric)
  stat_col <- switch(metric, t = "t value", p = "Pr(>|t|)")
  
  if (is.null(channels)) channels <- sort(unique(data[[channel_col]]))
  if (is.null(times)) times <- sort(unique(data[[time_col]]))
  
  stopifnot(
    length(channels) > 0L, !anyNA(channels), !anyDuplicated(channels),
    length(times) > 0L, !anyNA(times), !anyDuplicated(times)
  )
  
  # Fit one model per channel¨Ctime pair.
  grouped <- dplyr::group_by(data, .data[[channel_col]], .data[[time_col]])
  
  results <- dplyr::group_modify(grouped, function(group_data, key) {
    fit <- stats::lm(formula, data = group_data)
    coefficients <- coef(summary(fit))
    
    #print(coefficients)
    
    stat_value <- if (term %in% rownames(coefficients)) {
      unname(coefficients[term, stat_col])
    } else {
      NA_real_
    }
    
    data.frame(stat_value = stat_value)
  })
  
  # Place each statistic in its corresponding matrix cell.
  map <- matrix(
    NA_real_,
    nrow = length(channels),
    ncol = length(times),
    dimnames = list(as.character(channels), as.character(times))
  )
  
  row_idx <- match(results[[channel_col]], channels)
  col_idx <- match(results[[time_col]], times)
  keep <- !is.na(row_idx) & !is.na(col_idx)
  
  map[cbind(row_idx[keep], col_idx[keep])] <- results$stat_value[keep]
  
  return(map)
}


generate_perm_idx <- function(data, block_cols) {
  
  data %>%
    dplyr::ungroup() %>%
    dplyr::mutate(row_idx = dplyr::row_number()) %>%
    dplyr::group_by(dplyr::across(dplyr::all_of(block_cols))) %>%
    dplyr::mutate(
      perm_idx = row_idx[sample.int(dplyr::n())]
    ) %>%
    dplyr::ungroup() %>%
    dplyr::pull(perm_idx)
}

residualO_freedmanLane <- function(
    data,
    formula_null,
    channel_col = "Channel",
    time_col = "Time",
    unit_col = "TrialID") {
  
  stopifnot(
    inherits(formula_null, "formula"),
    all(c(channel_col, time_col, unit_col) %in% names(data)),
    !anyDuplicated(c(channel_col, time_col, unit_col)),
    !anyNA(data[c(channel_col, time_col, unit_col)])
  )
  
  # Identify the expected observation indices.
  unit_ids <- sort(unique(data[[unit_col]]))
  
  stopifnot(
    length(unit_ids) > 0L,
    all(unit_ids == seq_along(unit_ids))
  )
  
  # Group data by channel and time.
  grouped <- data %>%
    dplyr::group_by(
      .data[[channel_col]],
      .data[[time_col]]
    )
  
  results <- dplyr::group_modify(
    grouped,
    function(group_data, key) {
      
      # Ensure consistent observation ordering.
      group_data <- dplyr::arrange(
        group_data,
        .data[[unit_col]]
      )
      
      stopifnot(
        nrow(group_data) == length(unit_ids),
        all(group_data[[unit_col]] == unit_ids)
      )
      
      # Fit the reduced model.
      fit_null <- stats::lm(
        formula_null,
        data = group_data,
        na.action = na.fail
      )
      
      # Extract fitted values and residuals.
      group_data$Y_hat_null <- fitted(fit_null)
      group_data$residuals_null <- residuals(fit_null)
      
      return(group_data)
    }
  ) %>%
    dplyr::ungroup()
  
  return(results)
}


residualP_freedmanLane <- function(
    data,
    formula_full,
    term,
    perm_idx,
    channel_col = "Channel",
    time_col = "Time",
    unit_col = "TrialID",
    channels = NULL,
    times = NULL,
    metric = c("t", "p")) {
  
  stopifnot(
    inherits(formula_full, "formula"),
    is.symbol(formula_full[[2]]),
    is.character(term),
    length(term) == 1L,
    !is.na(term),
    all(c(channel_col, time_col, unit_col,
          "Y_hat_null", "residuals_null") %in% names(data)),
    !anyDuplicated(c(channel_col, time_col, unit_col)),
    !anyNA(data[c(channel_col, time_col, unit_col,
                  "Y_hat_null", "residuals_null")]),
    length(perm_idx) > 0L,
    is.numeric(perm_idx),
    !anyNA(perm_idx),
    all(sort(perm_idx) == seq_along(perm_idx))
  )
  
  metric <- match.arg(metric)
  
  stat_col <- switch(
    metric,
    t = "t value",
    p = "Pr(>|t|)"
  )
  
  if (is.null(channels))
    channels <- sort(unique(data[[channel_col]]))
  
  if (is.null(times))
    times <- sort(unique(data[[time_col]]))
  
  stopifnot(
    length(channels) > 0L,
    !anyNA(channels),
    !anyDuplicated(channels),
    length(times) > 0L,
    !anyNA(times),
    !anyDuplicated(times)
  )
  
  # Identify the response variable.
  response_var <- all.vars(formula_full)[1]
  
  # Group data by channel and time.
  grouped <- dplyr::group_by(
    data,
    .data[[channel_col]],
    .data[[time_col]]
  )
  
  results <- dplyr::group_modify(
    grouped,
    function(group_data, key) {
      
      # Ensure consistent observation ordering.
      group_data <- dplyr::arrange(
        group_data,
        .data[[unit_col]]
      )
      
      stopifnot(
        nrow(group_data) == length(perm_idx),
        all(group_data[[unit_col]] == seq_along(perm_idx))
      )
      
      # Construct the Freedman-Lane pseudo-response.
      perm_Y <- group_data$Y_hat_null +
        group_data$residuals_null[perm_idx]
      
      # Replace the original response.
      group_data[[response_var]] <- perm_Y
      
      # Fit the full model.
      fit_full <- stats::lm(
        formula_full,
        data = group_data,
        na.action = na.fail
      )
      
      coefficients <- coef(summary(fit_full))
      
      # Extract the statistic of interest.
      stat_value <- if (term %in% rownames(coefficients)) {
        unname(coefficients[term, stat_col])
      } else {
        NA_real_
      }
      
      data.frame(stat_value = stat_value)
    }
  )
  
  # Place each statistic in its corresponding matrix cell.
  map <- matrix(
    NA_real_,
    nrow = length(channels),
    ncol = length(times),
    dimnames = list(
      as.character(channels),
      as.character(times)
    )
  )
  
  row_idx <- match(results[[channel_col]], channels)
  col_idx <- match(results[[time_col]], times)
  
  keep <- !is.na(row_idx) & !is.na(col_idx)
  
  map[cbind(row_idx[keep], col_idx[keep])] <-
    results$stat_value[keep]
  
  return(map)
}


plot_eeg_map <- function(mat, title, times, nChan, channels) {
  
  fields::image.plot(
    x = times,
    y = seq_len(nChan),
    z = t(mat),
    xlab = "Time (ms)",
    ylab = "Channel",
    main = title,
    axes = FALSE
  )
  
  axis(1, at = seq(-200, 800, by = 200))
  axis(
    2,
    at = seq_len(nChan),
    labels = channels,
    las = 2,
    cex.axis = 0.6
  )
  box()
}
  
