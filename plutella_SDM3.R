#===============================#
# 1. Load Environmental Layers
#===============================#
library(mda)
library(gam)
library(earth)
library(xgboost)
library(terra)
library(dplyr)
library(corrplot)
library(biomod2)
library(ggplot2)
library(randomForest)
library(mgcv)
library(e1071)
library(gbm)
library(usdm)
library(cluster)
library(dendextend)
library(kernlab)
library(dismo)
library(sdm)
library(parallel)
library(parallelly)
library(rJava)
library(igraph)


# Load Bioclim + other environmental variables
bioclim_files <- list.files(path = "D:/Specie Distribution/Environmental data/Bioclim data", pattern = ".tif$", full.names = TRUE)
bioclim_stack <- rast(bioclim_files)
ref_raster <- bioclim_stack[[1]]

# Additional layers
ag_area <- rast("D:/Specie Distribution/Environmental data/Agriculture_area.tif")
elevation <- rast("D:/Specie Distribution/Environmental data/Elevation_area.tif")
wind_speed <- rast("D:/Specie Distribution/Environmental data/Wind speed.tif") 
solar_radiation <- rast("D:/Specie Distribution/Environmental data/Solar radiation.tif")
ndvi <- rast("D:/Specie Distribution/Environmental data/NDVI_area.tif")
LULC = rast("D:/Specie Distribution/Outputs/Brevicoryne_Output/LULC_reclassified.tif")

ag_area <- project(ag_area, ref_raster)
elevation <- project(elevation, ref_raster)
wind_speed <- project(wind_speed, ref_raster)
solar_radiation <- project(solar_radiation, ref_raster)
ndvi <- project(ndvi, ref_raster)
LULC = project(LULC, ref_raster)

ag_area <- resample(ag_area, ref_raster, method = "near")
elevation <- resample(elevation, ref_raster, method = "bilinear")
wind_speed <- resample(wind_speed, ref_raster, method = "bilinear")
solar_radiation <- resample(solar_radiation, ref_raster, method = "bilinear")
ndvi <- resample(ndvi, ref_raster, method = "bilinear")
LULC = resample(LULC, ref_raster, method = "bilinear")

# Combine all rasters
env_stack <- c(bioclim_stack, elevation, wind_speed, solar_radiation, ndvi,LULC)
print(names(env_stack))
names(env_stack) <- c(names(bioclim_stack), "Elevation", "Wind Speed", "Solar Radiation", "NDVI","LULC")
print(names(env_stack))

#===============================#
# 2. Load Occurrence Data
#===============================#

occ_data <- read.csv("D:/Specie Distribution/occurence data/Plutella xylostella.csv")
coordinates(occ_data) <- ~Longitude + Latitude
crs(occ_data) <- crs(env_stack, proj = TRUE)

occ_data@data$Species = occ_data$Species
str(occ_data@data)
names(occ_data@data)[names(occ_data@data) == "Species"] <- "species"

occ_data@data$species <- 1

#===============================#
# 3. Extract Env Data @ Presence Points
#===============================#
occ_vect = vect(occ_data)
occ_env_vals <- extract(env_stack, occ_vect)
occ_env_vals <- occ_env_vals[, -1]
print(occ_env_vals)
occ_env_vals <- na.omit(occ_env_vals)
print(occ_env_vals)
class(occ_env_vals)
#===============================#
# 4. Correlation Matrix
#===============================#
set.seed(42)
setwd("D:/Specie Distribution/Outputs/Plutella_Output")
png("correlation_plot_Case3.png", width = 3000, height = 3000, res = 300)
cor_matrix <- cor(occ_env_vals)
corrplot(cor_matrix, method = "color", type = "upper", tl.cex = 0.7, tl.col = "black")
dev.off()

# Dendrogram
png("Dendogram_case3.png", width = 3000, height = 3000, res = 300)
dist_mat <- dist(t(cor_matrix))
hc <- hclust(dist_mat)
plot(hc, main = "Environmental Variables Clustering", xlab = "", sub = "", cex = 1)
dev.off()

groups <- cutree(hc, h = 0.6)
grouped_vars <- split(names(groups), groups)
selected_vars <- sapply(grouped_vars, function(g) g[1])
selected_stack <- subset(env_stack, selected_vars)

#===============================#
# 5. VIF Filtering
#===============================#
vif_vals <- extract(selected_stack, occ_vect)
vif_vals = vif_vals[, -1]
vif_vals <- na.omit(vif_vals)
vif_result <- vifstep(vif_vals, th = 10)
print(vif_result)
final_vars1 <- vif_result@results$Variables
final_stack1 <- subset(selected_stack, final_vars1)
# View results
cat("Final variables (Presence-Only):/n")
print(names(final_stack1))

#=======================#
# 6. Prepare Environmental Stack
#=======================#
# Convert terra SpatRaster to raster Stack for compatibility with sdm
env_sdm <- stack(final_stack1)

###############################################
#=======================#
# 7. Create sdmData Object
#=======================#
set.seed(42)
sdm_data <- sdmData(species ~ ., 
                    train = occ_data, 
                    predictors = env_sdm,
                    bg = list(method = "gRandom", n = 1000))  # background points generated internally


#=======================#
# 8. Run Models
#=======================#
set.seed(42)
model <- sdm(species ~ ., 
             data = sdm_data,
             methods = c('maxent','glm','brt'),
             replication = "cv", 
             cv.folds = 5, 
             n = 3,
             parallelSetting = list(ncore = 4, method = "parallel"))


gui(model)

#=======================#
# 9. Evaluate Models
#=======================#
evals <- as.data.frame(getEvaluation(model))
evals$Model <- rep(c("maxent", "glm","brt"), length.out = nrow(evals))


eval_summary <- evals %>%
  group_by(Model) %>%
  summarise(
    Mean_AUC = mean(AUC, na.rm = TRUE),
    Mean_TSS = mean(TSS, na.rm = TRUE),
    SD_AUC = sd(AUC, na.rm = TRUE),
    SD_TSS = sd(TSS, na.rm = TRUE)
  )

print(eval_summary)

ggplot(evals, aes(x = Model, y = AUC)) +
  geom_boxplot(fill = "blue", alpha = 0.7) +
  labs(title = "Model AUC", y = "AUC") + theme_minimal()

ggplot(evals, aes(x = Model, y = TSS)) +
  geom_boxplot(fill = "green", alpha = 0.7) +
  labs(title = "Model TSS", y = "TSS") + theme_minimal()

write.csv(eval_summary, "D:/Specie Distribution/Outputs/Plutella_Output/model_evaluation_Case3.csv", row.names = FALSE)

#=======================#
# 10. Ensemble Prediction
#=======================#
ensemble_settings <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

ensemble_pred <- ensemble(
  model,
  newdata = env_sdm,
  setting = ensemble_settings,
  overwrite = TRUE
)

plot(rast(ensemble_pred), main = "Ensemble Prediction (Presence-Only)")
ensemble_rast <- rast(ensemble_pred)

performance_ens <- evaluates(sdm_data, ensemble_pred)
print(performance_ens)
performance_ens@statistics
performance_ens@threshold_based
writeRaster(ensemble_rast,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_Case3_ensemble_map.tif", overwrite = TRUE)

ensemble_rast = resample(ensemble_rast, ag_area, method = "bilinear")
ensemble_filter = mask(ensemble_rast, ag_area, maskvalue = 0)
plot(ensemble_filter)
writeRaster(ensemble_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter.tif", overwrite = TRUE)


#=======================#
# 11. Binary Map
#=======================#
thresh <- 0.21409                                                                                        # Use your actual TSS threshold here
print(thresh)

binary_map <- classify(ensemble_rast, rcl = matrix(c(-Inf, thresh, 0,
                                                     thresh, Inf, 1), 
                                                   ncol = 3, byrow = TRUE) )
plot(binary_map, main = "Binary Suitability Map")
writeRaster(ensemble_rast,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_Case3_binary_map.tif", overwrite = TRUE)

binary_map = resample(binary_map, ag_area, method = "bilinear")
binary_filter = mask(binary_map, ag_area, maskvalue = 0)
plot(binary_filter)
writeRaster(binary_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter.tif", overwrite = TRUE)


# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs <- africa_crs <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected <- project(binary_map, africa_crs, method = "near")

# Step 3: Recalculate area
cell_area_km2 <- prod(res(binary_projected)) / 1e6  # convert m² to km²
total_cells <- global(binary_projected, "sum", na.rm = TRUE)
total_area_km2 <- total_cells * cell_area_km2

print(total_area_km2)



#======================================#
# STEP 1: Skill Test (Binary Accuracy)
#======================================#
library(caret)
# Convert occurrence data from sp to terra vector
occ_vect <- vect(occ_data)  # if occ_data is SpatialPointsDataFrame

# Extract predicted binary values for presence points
occ_vect$prediction <- extract(binary_map, occ_vect)[,2]

# Create background points
set.seed(42)
bg_vect <- spatSample(binary_map, size = 1000, method = "random", na.rm = TRUE, as.points = TRUE)
bg_vect$species <- 0
bg_vect$prediction <- extract(binary_map, bg_vect)[,2]

# Combine data
occ_df <- data.frame(actual = 1, predicted = occ_vect$prediction)
bg_df <- data.frame(actual = 0, predicted = bg_vect$prediction)
all_points <- rbind(occ_df, bg_df)

# Convert to factors
all_points$actual <- factor(all_points$actual, levels = c(1,0))
all_points$predicted <- factor(all_points$predicted, , levels = c(1,0))

# Confusion matrix and skill metrics
conf <- confusionMatrix(
  table(Predicted = all_points$predicted, Actual = all_points$actual)
)
print(conf)


write.csv(as.table(conf), 
          "D:/Specie Distribution/Outputs/Plutella_Output/confusion_matrix_table_Case1.csv", 
          row.names = TRUE)
write.csv(as.data.frame(conf$overall), 
          "D:/Specie Distribution/Outputs/Plutella_Output/overall_metrics.csv")
write.csv(as.data.frame(conf$byClass), 
          "D:/Specie Distribution/Outputs/Plutella_Output/class_metrics.csv")
plot(binary_filter1)
dev.off()



#=======================#
# 12. Response Curves
#=======================#
response_data <- rcurve(model)
response_df <- as.data.frame(response_data$data)
write.csv(response_df, "D:/Specie Distribution/outputs/response_curves.csv", row.names = FALSE)

#=======================#
# 13. Variable Importance
#=======================#
var_imp <- getVarImp(model)
print(var_imp)
var_imp_df <- as.data.frame(var_imp@varImportanceMean)
print(var_imp_df)
write.csv(var_imp_df, "D:/Specie Distribution/outputs/variable_importance.csv", row.names = TRUE)

#=======================#
# 14. Future Projection 
#=======================#
#########future scenario 1 : BCC-CSM2-MR#############
future_files <- list.files("D:/Specie Distribution/Environmental data/Future/fut/BCC_245_41", pattern = ".tif$", full.names = TRUE)
reference_raster <- rast(future_files[1])

aligned_rasters <- list()

for (f in future_files) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster, stopOnError = FALSE)) {
    r <- resample(r, reference_raster, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters[[basename(f)]] <- r
}

# Combine
future_stack <- rast(aligned_rasters)
names(future_stack) <- gsub("\\.tif$", "", names(future_stack))
names(future_stack)
names(env_stack)
future_stack <- subset(future_stack, names(env_stack))

names(future_stack)
model@data@features.name

names(future_stack)[names(future_stack) == "Wind Speed"] <- "Wind.Speed"
names(future_stack)[names(future_stack) == "Solar Radiation"] <- "Solar.Radiation"
future_stack <- subset(future_stack, model@data@features.name)
names(future_stack)


ensemble_settings_future <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble <- ensemble(
  model,
  newdata = future_stack,
  setting = ensemble_settings_future,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_BCC.tif",
  overwrite = TRUE
)

plot(future_ensemble)

future_ensemble = resample(future_ensemble, ag_area, method = "bilinear")
ensemble_filter1 = mask(future_ensemble, ag_area, maskvalue = 0)
plot(ensemble_filter1)
writeRaster(ensemble_filter1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_BCC.tif", overwrite = TRUE)


performance_ens1 <- evaluates(sdm_data, future_ensemble)
print(performance_ens1)
performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh1 <- 0.15674                                                                                                                                  
print(thresh1)

binary_map1 <- classify(future_ensemble, rcl = matrix(c(-Inf, thresh1, 0,
                                                        thresh1, Inf, 1), 
                                                      ncol = 3, byrow = TRUE) )

plot(binary_map1)
writeRaster(binary_map1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_BCC_Plutella_case3_binary_map.tif", overwrite = TRUE)

binary_map1 = resample(binary_map1, ag_area, method = "bilinear")
binary_filter1 = mask(binary_map1, ag_area, maskvalue = 0)
plot(binary_filter1)
writeRaster(binary_filter1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_BCC.tif", overwrite = TRUE)


# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs1 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected1 <- project(binary_filter1, africa_crs1, method = "near")

# Step 3: Recalculate area
cell_area_km21 <- prod(res(binary_projected1)) / 1e6  # convert m² to km²
total_cells1 <- global(binary_projected1, "sum", na.rm = TRUE)
total_area_km21 <- total_cells1 * cell_area_km21

print(total_area_km21)

#########future scenario 2 : EC-EARTH3-VEG #############
future_files2 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/EA_245_41", pattern = ".tif$", full.names = TRUE)
reference_raster2 <- rast(future_files2[1])

aligned_rasters2 <- list()

for (f in future_files2) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster2, stopOnError = FALSE)) {
    r <- resample(r, reference_raster2, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters2[[basename(f)]] <- r
}

# Combine
future_stack2 <- rast(aligned_rasters2)
names(future_stack2) <- gsub("\\.tif$", "", names(future_stack2))
names(future_stack2)
names(env_stack)


future_stack2 <- subset(future_stack2, names(env_stack))
names(future_stack2)
model@data@features.name

names(future_stack2)[names(future_stack2) == "Wind Speed"] <- "Wind.Speed"
names(future_stack2)[names(future_stack2) == "Solar Radiation"] <- "Solar.Radiation"
future_stack2 <- subset(future_stack2, model@data@features.name)
names(future_stack2)

ensemble_settings_future2 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble2 <- ensemble(
  model,
  newdata = future_stack2,
  setting = ensemble_settings_future2,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_EA.tif",
  overwrite = TRUE
)

plot(future_ensemble2)

future_ensemble2 = resample(future_ensemble2, ag_area, method = "bilinear")
ensemle_filter2 = mask(future_ensemble2, ag_area, maskvalue = 0)
plot(ensemle_filter2)
writeRaster(ensemle_filter2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_EA.tif", overwrite = TRUE)

performance_ens2 <- evaluates(sdm_data, future_ensemble2)
print(performance_ens2)

performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh2 <- 0.15617                                                                                                                             
print(thresh2)

binary_map2 <- classify(future_ensemble2, rcl = matrix(c(-Inf, thresh2, 0,
                                                         thresh2, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map2)

writeRaster(binary_map2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_EA.tif", overwrite = TRUE)

binary_map2 = resample(binary_map2, ag_area, method = "bilinear")
binary_filter2 = mask(binary_map2, ag_area, maskvalue = 0)
plot(binary_filter2)
writeRaster(binary_filter2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_EA.tif", overwrite = TRUE)


# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs2 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected2 <- project(binary_map2, africa_crs2, method = "near")

# Step 3: Recalculate area
cell_area_km22 <- prod(res(binary_projected2)) / 1e6  # convert m² to km²
total_cells2 <- global(binary_projected2, "sum", na.rm = TRUE)
total_area_km22 <- total_cells2 * cell_area_km22

print(total_area_km22)

#########future scenario 3#############
future_files3 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/MPI_245_41", pattern = ".tif$", full.names = TRUE)
reference_raster3 <- rast(future_files3[1])

aligned_rasters3 <- list()

for (f in future_files3) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster3, stopOnError = FALSE)) {
    r <- resample(r, reference_raster3, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters3[[basename(f)]] <- r
}

# Combine
future_stack3 <- rast(aligned_rasters3)
names(future_stack3) <- gsub("\\.tif$", "", names(future_stack3))
names(future_stack3)
names(env_stack)
future_stack3 <- subset(future_stack3, names(env_stack))

names(future_stack3)
model@data@features.name


ensemble_settings_future3 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')
names(future_stack3)[names(future_stack3) == "Wind Speed"] <- "Wind.Speed"
names(future_stack3)[names(future_stack3) == "Solar Radiation"] <- "Solar.Radiation"
future_stack3 <- subset(future_stack3, model@data@features.name)
names(future_stack3)
future_ensemble3 <- ensemble(
  model,
  newdata = future_stack3,
  setting = ensemble_settings_future3,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_MPI.tif",
  overwrite = TRUE
)

plot(future_ensemble3)
future_ensemble3 = resample(future_ensemble3, ag_area, method = "bilinear")
ensemle_filter3 = mask(future_ensemble3, ag_area, maskvalue = 0)
plot(ensemle_filter3)
writeRaster(ensemle_filter3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_MPI.tif", overwrite = TRUE)


performance_ens3 <- evaluates(sdm_data, future_ensemble3)
print(performance_ens3)
performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh3 <- 0.15617                                                                                                                                   
print(thresh3)

binary_map3 <- classify(future_ensemble3, rcl = matrix(c(-Inf, thresh3, 0,
                                                         thresh3, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map3)

writeRaster(binary_map3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_MPI.tif", overwrite = TRUE)

binary_map3 = resample(binary_map3, ag_area, method = "bilinear")
binary_filter3 = mask(binary_map3, ag_area, maskvalue = 0)
plot(binary_filter3)
writeRaster(binary_filter3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_MPI.tif", overwrite = TRUE)

# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs3 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected3 <- project(binary_map3, africa_crs3, method = "near")

# Step 3: Recalculate area
cell_area_km23 <- prod(res(binary_projected3)) / 1e6  # convert m² to km²
total_cells3 <- global(binary_projected3, "sum", na.rm = TRUE)
total_area_km23 <- total_cells3 * cell_area_km23

print(total_area_km23)

#########future scenario 4#############
future_files4 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/UKES_245_41", pattern = ".tif$", full.names = TRUE)
reference_raster4 <- rast(future_files4[1])

aligned_rasters4 <- list()

for (f in future_files4) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster4, stopOnError = FALSE)) {
    r <- resample(r, reference_raster4, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters4[[basename(f)]] <- r
}

# Combine
future_stack4 <- rast(aligned_rasters4)
names(future_stack4) <- gsub("\\.tif$", "", names(future_stack4))
names(future_stack4)
names(env_stack)

names(future_stack4)
model@data@features.name

names(future_stack4)[names(future_stack4) == "Wind Speed"] <- "Wind.Speed"
names(future_stack4)[names(future_stack4) == "Solar Radiation"] <- "Solar.Radiation"
future_stack4 <- subset(future_stack, model@data@features.name)
names(future_stack4)
ensemble_settings_future4 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble4 <- ensemble(
  model,
  newdata = future_stack4,
  setting = ensemble_settings_future4,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_UKES_Plutella_case3_ensemble_map.tif",
  overwrite = TRUE
)

plot(future_ensemble4)
future_ensemble4 = resample(future_ensemble4, ag_area, method = "bilinear")
ensemble_filter4 = mask(future_ensemble4, ag_area, maskvalue = 0)
plot(ensemble_filter4)
writeRaster(ensemble_filter4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_UKES.tif", overwrite = TRUE)

performance_ens4 <- evaluates(sdm_data, future_ensemble4)
print(performance_ens4)
performance_ens1@statistics
performance_ens1@threshold_based


#########################################################################################
thresh4 <- 0.15674                                                                                                                       
print(thresh4)

binary_map4 <- classify(future_ensemble4, rcl = matrix(c(-Inf, thresh4, 0,
                                                         thresh4, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map4)

writeRaster(binary_map4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_UKES.tif", overwrite = TRUE)
binary_map4 = resample(binary_map4, ag_area, method = "bilinear")
binary_filter4 = mask(binary_map4, ag_area, maskvalue = 0)
plot(binary_filter4)
writeRaster(binary_filter4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_UKES.tif", overwrite = TRUE)

# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs4 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected4 <- project(binary_map4, africa_crs4, method = "near")

# Step 3: Recalculate area
cell_area_km24 <- prod(res(binary_projected4)) / 1e6  # convert m² to km²
total_cells4 <- global(binary_projected4, "sum", na.rm = TRUE)
total_area_km24 <- total_cells4 * cell_area_km24

print(total_area_km24)


#=============================================#
# STEP 2: Scenario Robustness Map (Agreement)
#=============================================#
binary_map1 <- resample(binary_map1, binary_map, method = "near")
binary_map2 <- resample(binary_map2, binary_map, method = "near")
binary_map3 <- resample(binary_map3, binary_map, method = "near")
binary_map4 <- resample(binary_map4, binary_map, method = "near")

binary_stack <- c(binary_map1, binary_map2, binary_map3, binary_map4)
agreement_map <- round(sum(binary_stack))
plot(agreement_map, main = "Agreement Across Future Scenarios")
writeRaster(agreement_map, "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_agreement_map_case3.tif", overwrite=TRUE)

agreement_map = round(resample(agreement_map, ag_area, method = "bilinear"))
agreement_filter = mask(agreement_map, ag_area, maskvalue = 0)
plot(agreement_filter)
writeRaster(agreement_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_agreement_map_case3_filter.tif", overwrite = TRUE)


rcl_matrix <- matrix(c(
  0, 1.00,  # 0 becomes 1.00 (100% robust)
  1, 0.75,  # 1 becomes 0.75 (75% robust)
  2, 0.50,  # 2 becomes 0.50 (50% robust)
  3, 0.75,  # 3 becomes 0.75 (75% robust)
  4, 1.00   # 4 becomes 1.00 (100% robust)
), ncol = 2, byrow = TRUE)

# Reclassify
robust_areas <- classify(agreement_map, rcl = rcl_matrix)
plot(robust_areas, main = "Robustly Suitable Areas")
writeRaster(robust_areas, "D:/Specie Distribution/Outputs/Plutella_Output/PLutella_robustness_map_case3.tif", overwrite=TRUE)

#===============================================#
# STEP 3: Stable Habitat Map (Current ∩ Future)
#===============================================#
stable_map <- binary_map * binary_map4
plot(stable_map, main = "Stable Habitat (Present & Future)")
writeRaster(stable_map, "D:/Specie Distribution/Outputs/Plutella_Output/stable_habitat_map4.tif", overwrite=TRUE)

#=====================================#
# STEP 4: Pairwise Comparison Heatmap
#=====================================#
library(pheatmap)

r_stack <- c(binary_map1, binary_map2, binary_map3, binary_map4)
names(r_stack) <- c("BCC-CSM2-MR", "EC-Earth3-Veg", "MPI-ESM1-2-HR", "UKESM1-0-LL")
cor_matrix <- layerCor(r_stack, fun = "pearson")$cor

png("D:/Specie Distribution/Outputs/Plutella_Output/pairwise_similarity_heatmap_case3.png", width = 3000, height = 3000, res = 300)
pheatmap(cor_matrix, 
         cluster_rows = TRUE, 
         cluster_cols = TRUE, 
         display_numbers = TRUE,
         main = "Pairwise Similarity Between GCM Predictions")
dev.off()

dev.off()


######################################RANGE SHIFT #####################################

plot(binary_map1)

names()
print(future_stack)
print(future_stack2)
print(future_stack3)
print(future_stack4)

future_stack2 <- resample(future_stack2, future_stack4, method = "bilinear")
future_stack3 <- resample(future_stack3, future_stack4, method = "bilinear")
future_stack <- resample(future_stack, future_stack4, method = "bilinear")

print(future_stack)

mean_future_stack <- (future_stack + future_stack2 + future_stack3 + future_stack4) / 4
names(mean_future_stack)


mean_ensemble_settings_future <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

mean_future_ensemble <- ensemble(
  model,
  newdata = mean_future_stack,
  setting = mean_ensemble_settings_future,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_ensemble_map_Case3.tif",
  overwrite = TRUE
)


plot(mean_future_ensemble)

mean_future_ensemble = resample(mean_future_ensemble, ag_area, method = "bilinear")
mean_future_ensemble_filter = mask(mean_future_ensemble, ag_area, maskvalue = 0)
plot(mean_future_ensemble_filter)
writeRaster(mean_future_ensemble_filter,"D:/Specie Distribution/Outputs/Plutella_Output/final_consensus_future_ensemble_map_Case3_filter.tif", overwrite = TRUE)


mean_performance_ens <- evaluates(sdm_data, mean_future_ensemble)
print(mean_performance_ens)

threshold_val <- 0.15674                                      # Use your TSS threshold here

binary_final <- classify(mean_future_ensemble, rcl = matrix(c(-Inf, threshold_val, 0,
                                                              threshold_val, Inf, 1), 
                                                            ncol = 3, byrow = TRUE))
plot(binary_final, main = "Final Future Binary Map")
writeRaster(binary_final, 
            "D:/Specie Distribution/Outputs/Plutella_Output/final_consensus_future_binary_map_Case3.tif", 
            overwrite = TRUE)

binary_final = resample(binary_final, ag_area, method = "bilinear")
binary_final_filter = mask(binary_final, ag_area, maskvalue = 0)
plot(binary_final_filter)
writeRaster(binary_final_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_binary_map_case3_filter.tif", overwrite = TRUE)


range_shift <- round(binary_final - binary_map)  # binary_map is your current binary

# Reclassify shift
rcl_shift <- matrix(c(-1.5, -0.5, 1,   # Loss
                      -0.5, 0.5, 2,    # Stable
                      0.5, 1.5, 3),   # Gain
                    ncol = 3, byrow = TRUE)

shift_classified <- classify(range_shift, rcl_shift)

plot(shift_classified, 
     col = c("red", "gray", "green"), 
     main = "Range Shift Based on BCC-CSM2-MR & UKESM1-0-LL Ensemble")

legend("topright", legend = c("Loss", "Stable", "Gain"),
       fill = c("red", "gray", "green"))

writeRaster(shift_classified, 
            "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_range_shift_map_case3.tif", 
            overwrite = TRUE)

shift_classified = resample(shift_classified, ag_area, method = "bilinear")
shift_classified_filter = mask(shift_classified, ag_area, maskvalue = 0)
plot(shift_classified_filter)
writeRaster(shift_classified_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_range_shift_map_case3_filter.tif", overwrite = TRUE)



# Optional: Save as PNG
png("D:/Specie Distribution/Outputs/Plutella_Output/final_range_shift_plot_case3.png", width = 3000, height = 3000, res = 300)
plot(shift_classified, 
     col = c("red", "gray", "green"), 
     main = "Range Shift Based on EC-Earth3 & MPI Ensemble")
legend("topright", legend = c("Loss", "Stable", "Gain"),
       fill = c("red", "gray", "green"))
dev.off()

#======================================#
# STEP 1: Skill Test (Binary Accuracy)
#======================================#
library(caret)
# Convert occurrence data from sp to terra vector
occ_vect <- vect(occ_data)  # if occ_data is SpatialPointsDataFrame

# Extract predicted binary values for presence points
occ_vect$prediction <- extract(binary_map, occ_vect)[,2]

# Create background points
set.seed(42)
bg_vect <- spatSample(binary_map, size = 1000, method = "random", na.rm = TRUE, as.points = TRUE)
bg_vect$species <- 0
bg_vect$prediction <- extract(binary_map, bg_vect)[,2]

# Combine data
occ_df <- data.frame(actual = 1, predicted = occ_vect$prediction)
bg_df <- data.frame(actual = 0, predicted = bg_vect$prediction)
all_points <- rbind(occ_df, bg_df)

# Convert to factors
all_points$actual <- factor(all_points$actual)
all_points$predicted <- factor(all_points$predicted)

# Confusion matrix and skill metrics
conf <- confusionMatrix(
  table(Predicted = all_points$predicted, Actual = all_points$actual)
)
print(conf)


write.csv(as.table(conf), 
          "D:/Specie Distribution/Outputs/Plutella_Output/confusion_matrix_table_Case1.csv", 
          row.names = TRUE)
write.csv(as.data.frame(conf$overall), 
          "D:/Specie Distribution/Outputs/Plutella_Output/overall_metrics.csv")
write.csv(as.data.frame(conf$byClass), 
          "D:/Specie Distribution/Outputs/Plutella_Output/class_metrics.csv")
plot(binary_filter1)
dev.off()


########################SSP585###################################################

#########future scenario 1 : BCC-CSM2-MR#############
future_files <- list.files("D:/Specie Distribution/Environmental data/Future/fut/BCC_585_41", pattern = ".tif$", full.names = TRUE)
reference_raster <- rast(future_files[1])

aligned_rasters <- list()

for (f in future_files) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster, stopOnError = FALSE)) {
    r <- resample(r, reference_raster, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters[[basename(f)]] <- r
}

# Combine
future_stack <- rast(aligned_rasters)
names(future_stack) <- gsub("\\.tif$", "", names(future_stack))
names(future_stack)
names(env_stack)
future_stack <- subset(future_stack, names(env_stack))

names(future_stack)
model@data@features.name

names(future_stack)[names(future_stack) == "Wind Speed"] <- "Wind.Speed"
names(future_stack)[names(future_stack) == "Solar Radiation"] <- "Solar.Radiation"
future_stack <- subset(future_stack, model@data@features.name)
names(future_stack)


ensemble_settings_future <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble <- ensemble(
  model,
  newdata = future_stack,
  setting = ensemble_settings_future,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_BCC_585.tif",
  overwrite = TRUE
)

plot(future_ensemble)

future_ensemble = resample(future_ensemble, ag_area, method = "bilinear")
ensemble_filter1 = mask(future_ensemble, ag_area, maskvalue = 0)
plot(ensemble_filter1)
writeRaster(ensemble_filter1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_BCC_585.tif", overwrite = TRUE)


performance_ens1 <- evaluates(sdm_data, future_ensemble)
print(performance_ens1)
performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh1 <- 0.12617                                                                                                                                  
print(thresh1)

binary_map1 <- classify(future_ensemble, rcl = matrix(c(-Inf, thresh1, 0,
                                                        thresh1, Inf, 1), 
                                                      ncol = 3, byrow = TRUE) )

plot(binary_map1)
writeRaster(binary_map1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_BCC_Plutella_case3_binary_map_585.tif", overwrite = TRUE)

binary_map1 = resample(binary_map1, ag_area, method = "bilinear")
binary_filter1 = mask(binary_map1, ag_area, maskvalue = 0)
plot(binary_filter1)
writeRaster(binary_filter1,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_BCC_585.tif", overwrite = TRUE)


# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs1 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected1 <- project(binary_filter1, africa_crs1, method = "near")

# Step 3: Recalculate area
cell_area_km21 <- prod(res(binary_projected1)) / 1e6  # convert m² to km²
total_cells1 <- global(binary_projected1, "sum", na.rm = TRUE)
total_area_km21 <- total_cells1 * cell_area_km21

print(total_area_km21)

#########future scenario 2 : EC-EARTH3-VEG #############
future_files2 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/EA_585_41", pattern = ".tif$", full.names = TRUE)
reference_raster2 <- rast(future_files2[1])

aligned_rasters2 <- list()

for (f in future_files2) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster2, stopOnError = FALSE)) {
    r <- resample(r, reference_raster2, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters2[[basename(f)]] <- r
}

# Combine
future_stack2 <- rast(aligned_rasters2)
names(future_stack2) <- gsub("\\.tif$", "", names(future_stack2))
names(future_stack2)
names(env_stack)


future_stack2 <- subset(future_stack2, names(env_stack))
names(future_stack2)
model@data@features.name

names(future_stack2)[names(future_stack2) == "Wind Speed"] <- "Wind.Speed"
names(future_stack2)[names(future_stack2) == "Solar Radiation"] <- "Solar.Radiation"
future_stack2 <- subset(future_stack2, model@data@features.name)
names(future_stack2)

ensemble_settings_future2 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble2 <- ensemble(
  model,
  newdata = future_stack2,
  setting = ensemble_settings_future2,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_EA_585.tif",
  overwrite = TRUE
)

plot(future_ensemble2)

future_ensemble2 = resample(future_ensemble2, ag_area, method = "bilinear")
ensemle_filter2 = mask(future_ensemble2, ag_area, maskvalue = 0)
plot(ensemle_filter2)
writeRaster(ensemle_filter2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_EA_585.tif", overwrite = TRUE)

performance_ens2 <- evaluates(sdm_data, future_ensemble2)
print(performance_ens2)

performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh2 <- 0.12617                                                                                                                                      
print(thresh2)

binary_map2 <- classify(future_ensemble2, rcl = matrix(c(-Inf, thresh2, 0,
                                                         thresh2, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map2)

writeRaster(binary_map2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_EA_585.tif", overwrite = TRUE)

binary_map2 = resample(binary_map2, ag_area, method = "bilinear")
binary_filter2 = mask(binary_map2, ag_area, maskvalue = 0)
plot(binary_filter2)
writeRaster(binary_filter2,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_EA_585.tif", overwrite = TRUE)


# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs2 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected2 <- project(binary_map2, africa_crs2, method = "near")

# Step 3: Recalculate area
cell_area_km22 <- prod(res(binary_projected2)) / 1e6  # convert m² to km²
total_cells2 <- global(binary_projected2, "sum", na.rm = TRUE)
total_area_km22 <- total_cells2 * cell_area_km22

print(total_area_km22)

#########future scenario 3#############
future_files3 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/MPI_585_41", pattern = ".tif$", full.names = TRUE)
reference_raster3 <- rast(future_files3[1])

aligned_rasters3 <- list()

for (f in future_files3) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster3, stopOnError = FALSE)) {
    r <- resample(r, reference_raster3, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters3[[basename(f)]] <- r
}

# Combine
future_stack3 <- rast(aligned_rasters3)
names(future_stack3) <- gsub("\\.tif$", "", names(future_stack3))
names(future_stack3)
names(env_stack)
future_stack3 <- subset(future_stack3, names(env_stack))

names(future_stack3)
model@data@features.name


ensemble_settings_future3 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')
names(future_stack3)[names(future_stack3) == "Wind Speed"] <- "Wind.Speed"
names(future_stack3)[names(future_stack3) == "Solar Radiation"] <- "Solar.Radiation"
future_stack3 <- subset(future_stack3, model@data@features.name)
names(future_stack3)
future_ensemble3 <- ensemble(
  model,
  newdata = future_stack3,
  setting = ensemble_settings_future3,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_MPI_585.tif",
  overwrite = TRUE
)

plot(future_ensemble3)
future_ensemble3 = resample(future_ensemble3, ag_area, method = "bilinear")
ensemle_filter3 = mask(future_ensemble3, ag_area, maskvalue = 0)
plot(ensemle_filter3)
writeRaster(ensemle_filter3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_MPI_585.tif", overwrite = TRUE)


performance_ens3 <- evaluates(sdm_data, future_ensemble3)
print(performance_ens3)
performance_ens1@statistics
performance_ens1@threshold_based


######################################
thresh3 <- 0.12617                                                                                                                                   
print(thresh3)

binary_map3 <- classify(future_ensemble3, rcl = matrix(c(-Inf, thresh3, 0,
                                                         thresh3, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map3)

writeRaster(binary_map3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_MPI_585.tif", overwrite = TRUE)

binary_map3 = resample(binary_map3, ag_area, method = "bilinear")
binary_filter3 = mask(binary_map3, ag_area, maskvalue = 0)
plot(binary_filter3)
writeRaster(binary_filter3,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_MPI_585.tif", overwrite = TRUE)

# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs3 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected3 <- project(binary_map3, africa_crs3, method = "near")

# Step 3: Recalculate area
cell_area_km23 <- prod(res(binary_projected3)) / 1e6  # convert m² to km²
total_cells3 <- global(binary_projected3, "sum", na.rm = TRUE)
total_area_km23 <- total_cells3 * cell_area_km23

print(total_area_km23)

#########future scenario 4#############
future_files4 <- list.files("D:/Specie Distribution/Environmental data/Future/fut/UKES_585_41", pattern = ".tif$", full.names = TRUE)
reference_raster4 <- rast(future_files4[1])

aligned_rasters4 <- list()

for (f in future_files4) {
  r <- rast(f)
  
  if (!compareGeom(r, reference_raster4, stopOnError = FALSE)) {
    r <- resample(r, reference_raster4, method = "bilinear")  # Use method="near" if raster is categorical (like LULC)
  }
  
  aligned_rasters4[[basename(f)]] <- r
}

# Combine
future_stack4 <- rast(aligned_rasters4)
names(future_stack4) <- gsub("\\.tif$", "", names(future_stack4))
names(future_stack4)
names(env_stack)

names(future_stack4)
model@data@features.name

names(future_stack4)[names(future_stack4) == "Wind Speed"] <- "Wind.Speed"
names(future_stack4)[names(future_stack4) == "Solar Radiation"] <- "Solar.Radiation"
future_stack4 <- subset(future_stack, model@data@features.name)
names(future_stack4)
ensemble_settings_future4 <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

future_ensemble4 <- ensemble(
  model,
  newdata = future_stack4,
  setting = ensemble_settings_future4,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Future_UKES_Plutella_case3_ensemble_map_585.tif",
  overwrite = TRUE
)

plot(future_ensemble4)
future_ensemble4 = resample(future_ensemble4, ag_area, method = "bilinear")
ensemble_filter4 = mask(future_ensemble4, ag_area, maskvalue = 0)
plot(ensemble_filter4)
writeRaster(ensemble_filter4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_ensemble_map_filter_UKES_585.tif", overwrite = TRUE)

performance_ens4 <- evaluates(sdm_data, future_ensemble4)
print(performance_ens4)
performance_ens1@statistics
performance_ens1@threshold_based


#########################################################################################
thresh4 <- 0.12617                                                                                                                                
print(thresh4)

binary_map4 <- classify(future_ensemble4, rcl = matrix(c(-Inf, thresh4, 0,
                                                         thresh4, Inf, 1), 
                                                       ncol = 3, byrow = TRUE) )
plot(binary_map4)

writeRaster(binary_map4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_UKES_585.tif", overwrite = TRUE)
binary_map4 = resample(binary_map4, ag_area, method = "bilinear")
binary_filter4 = mask(binary_map4, ag_area, maskvalue = 0)
plot(binary_filter4)
writeRaster(binary_filter4,"D:/Specie Distribution/Outputs/Plutella_Output/Future_Plutella_case3_binary_map_filter_UKES_585.tif", overwrite = TRUE)

# Step 1: Define an equal-area CRS (example: Africa Albers)
africa_crs4 <- "+proj=aea +lat_1=7 +lat_2=-32 +lat_0=0 +lon_0=25 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# Step 2: Reproject binary map
binary_projected4 <- project(binary_map4, africa_crs4, method = "near")

# Step 3: Recalculate area
cell_area_km24 <- prod(res(binary_projected4)) / 1e6  # convert m² to km²
total_cells4 <- global(binary_projected4, "sum", na.rm = TRUE)
total_area_km24 <- total_cells4 * cell_area_km24

print(total_area_km24)


#=============================================#
# STEP 2: Scenario Robustness Map (Agreement)
#=============================================#
binary_map1 <- resample(binary_map1, binary_map, method = "near")
binary_map2 <- resample(binary_map2, binary_map, method = "near")
binary_map3 <- resample(binary_map3, binary_map, method = "near")
binary_map4 <- resample(binary_map4, binary_map, method = "near")

binary_stack <- c(binary_map1, binary_map2, binary_map3, binary_map4)
agreement_map <- round(sum(binary_stack))
plot(agreement_map, main = "Agreement Across Future Scenarios")
writeRaster(agreement_map, "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_agreement_map_case3_585.tif", overwrite=TRUE)

agreement_map = round(resample(agreement_map, ag_area, method = "bilinear"))
agreement_filter = mask(agreement_map, ag_area, maskvalue = 0)
plot(agreement_filter)
writeRaster(agreement_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_agreement_map_case3_filter_585.tif", overwrite = TRUE)


rcl_matrix <- matrix(c(
  0, 1.00,  # 0 becomes 1.00 (100% robust)
  1, 0.75,  # 1 becomes 0.75 (75% robust)
  2, 0.50,  # 2 becomes 0.50 (50% robust)
  3, 0.75,  # 3 becomes 0.75 (75% robust)
  4, 1.00   # 4 becomes 1.00 (100% robust)
), ncol = 2, byrow = TRUE)

# Reclassify
robust_areas <- classify(agreement_map, rcl = rcl_matrix)
plot(robust_areas, main = "Robustly Suitable Areas")
writeRaster(robust_areas, "D:/Specie Distribution/Outputs/Plutella_Output/PLutella_robustness_map_case3_585.tif", overwrite=TRUE)

#===============================================#
# STEP 3: Stable Habitat Map (Current ∩ Future)
#===============================================#
stable_map <- binary_map * binary_map4
plot(stable_map, main = "Stable Habitat (Present & Future)")
writeRaster(stable_map, "D:/Specie Distribution/Outputs/Plutella_Output/stable_habitat_map4.tif", overwrite=TRUE)

#=====================================#
# STEP 4: Pairwise Comparison Heatmap
#=====================================#
library(pheatmap)

r_stack <- c(binary_map1, binary_map2, binary_map3, binary_map4)
names(r_stack) <- c("BCC-CSM2-MR", "EC-Earth3-Veg", "MPI-ESM1-2-HR", "UKESM1-0-LL")
cor_matrix <- layerCor(r_stack, fun = "pearson")$cor

png("D:/Specie Distribution/Outputs/Plutella_Output/pairwise_similarity_heatmap_case3.png", width = 3000, height = 3000, res = 300)
pheatmap(cor_matrix, 
         cluster_rows = TRUE, 
         cluster_cols = TRUE, 
         display_numbers = TRUE,
         main = "Pairwise Similarity Between GCM Predictions")
dev.off()

dev.off()


######################################RANGE SHIFT #####################################

plot(binary_map1)

names()
print(future_stack)
print(future_stack2)
print(future_stack3)
print(future_stack4)

future_stack2 <- resample(future_stack2, future_stack4, method = "bilinear")
future_stack3 <- resample(future_stack3, future_stack4, method = "bilinear")
future_stack <- resample(future_stack, future_stack4, method = "bilinear")

print(future_stack)

mean_future_stack <- (future_stack + future_stack2 + future_stack3 + future_stack4) / 4
names(mean_future_stack)


mean_ensemble_settings_future <- list(method = 'weighted', stat = 'tss', opt = 2, expr = 'tss > 0.7')

mean_future_ensemble <- ensemble(
  model,
  newdata = mean_future_stack,
  setting = mean_ensemble_settings_future,
  filename = "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_ensemble_map_Case3_585.tif",
  overwrite = TRUE
)


plot(mean_future_ensemble)

mean_future_ensemble = resample(mean_future_ensemble, ag_area, method = "bilinear")
mean_future_ensemble_filter = mask(mean_future_ensemble, ag_area, maskvalue = 0)
plot(mean_future_ensemble_filter)
writeRaster(mean_future_ensemble_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_ensemble_map_Case3_filter_585.tif", overwrite = TRUE)


mean_performance_ens <- evaluates(sdm_data, mean_future_ensemble)
print(mean_performance_ens)

threshold_val <- 0.12617                                               # Use your TSS threshold here

binary_final <- classify(mean_future_ensemble, rcl = matrix(c(-Inf, threshold_val, 0,
                                                              threshold_val, Inf, 1), 
                                                            ncol = 3, byrow = TRUE))
plot(binary_final, main = "Final Future Binary Map")
writeRaster(binary_final, 
            "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_binary_map_Case3_585.tif", 
            overwrite = TRUE)

binary_final = resample(binary_final, ag_area, method = "bilinear")
binary_final_filter = mask(binary_final, ag_area, maskvalue = 0)
plot(binary_final_filter)
writeRaster(binary_final_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_consensus_future_binary_map_case3_filter_585.tif", overwrite = TRUE)


range_shift <- round(binary_final - binary_map)  # binary_map is your current binary

# Reclassify shift
rcl_shift <- matrix(c(-1.5, -0.5, 1,   # Loss
                      -0.5, 0.5, 2,    # Stable
                      0.5, 1.5, 3),   # Gain
                    ncol = 3, byrow = TRUE)

shift_classified <- classify(range_shift, rcl_shift)

plot(shift_classified, 
     col = c("red", "gray", "green"), 
     main = "Range Shift Based on BCC-CSM2-MR & UKESM1-0-LL Ensemble")

legend("topright", legend = c("Loss", "Stable", "Gain"),
       fill = c("red", "gray", "green"))

writeRaster(shift_classified, 
            "D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_range_shift_map_case3_585.tif", 
            overwrite = TRUE)

shift_classified = resample(shift_classified, ag_area, method = "bilinear")
shift_classified_filter = mask(shift_classified, ag_area, maskvalue = 0)
plot(shift_classified_filter)
writeRaster(shift_classified_filter,"D:/Specie Distribution/Outputs/Plutella_Output/Plutella_final_range_shift_map_case3_filter_585.tif", overwrite = TRUE)



# Optional: Save as PNG
png("D:/Specie Distribution/Outputs/Plutella_Output/final_range_shift_plot_case3.png", width = 3000, height = 3000, res = 300)
plot(shift_classified, 
     col = c("red", "gray", "green"), 
     main = "Range Shift Based on EC-Earth3 & MPI Ensemble")
legend("topright", legend = c("Loss", "Stable", "Gain"),
       fill = c("red", "gray", "green"))
dev.off()