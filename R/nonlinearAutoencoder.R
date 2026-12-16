fitNonlinearAutoencoder <- function(ods, q, thetaRange=c(1e-2, 1e3), 
                    convergence=1e-5, iterations=15, initialize=TRUE,
                    control=list(), BPPARAM=bpparam()){
    library(tensorflow)
    require(keras3)
    # Check input
    checkOutriderDataSet(ods)
    checkCountRequirements(ods)
    checkSizeFactors(ods)
    checkThetaRange(thetaRange)

    model <- keras_model_sequential(input_shape = dim(ods)[1]) %>%
      layer_dense(q * 2, activation = 'relu') %>%
      layer_dense(q) %>%
      layer_dense(q * 2, activation = 'relu') %>%
      layer_dense(dim(ods)[1])
    
    model %>% compile(optimizer = "adam", loss = loss_mean_squared_error, metrics = "accuracy")
    
    counts <- ods@assays@data@listData[["counts"]]
    t_counts <- t(counts)
    
    model %>% keras3::fit(t_counts, t_counts, epochs = 15)
    
    # add correction factors


    correctionFactors <- t(predict(model, batch_size=1, t_counts))
    correctionFactors[correctionFactors<1] <- 1
    print(correctionFactors)

    stopifnot(identical(dim(counts(ods)), dim(correctionFactors)))
    normalizationFactors(ods) <- correctionFactors
    
    # add additional values for the user to the object
    metadata(ods)[['dim']] <- dim(ods)
    # metadata(ods)[['loss']] <- lossList
    # metadata(ods)[['convList']] <- lossList
    
    validObject(ods)

    ods <- fit(ods, BPPARAM=BPPARAM)
    return(ods)
}

