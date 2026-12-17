# Urban heat in Germany's 78 large cities: a 100 m surface heat island model validated on unseen cities, and heat risk around 2030

**Ayoub Oihi**

Independent researcher, Schwetzingen, Germany

Corresponding author: Ayoub Oihi, ayouboihi9@gmail.com

## Abstract

Heat is Germany's deadliest weather hazard and is strongest in cities. We mapped the summer daytime surface urban heat island (SUHI) at 100 m for all 78 German cities with at least 100,000 inhabitants (26.2 million people) from 3,813 Landsat 8/9 scenes (2013–2025), against green cropland and grassland outside each city, with a per-scene elevation correction. Population-weighted SUHI ranged from 2.6 K to 6.0 K, and 10.1 million residents live in cells more than 5 K warmer than their surroundings. City SUHI was larger where hot days are fewer (Spearman −0.45), consistent with stronger daytime heat islands in humid climates. XGBoost and a U-Net trained on 29 land-cover, built-form, terrain and city-climate predictors reproduced SUHI in cities they had never seen; their mean reached a leave-city-out R² of 0.90 (RMSE 1.21 K). The map agreed with the German Weather Service air-temperature heat-island map at 1 km (Spearman 0.64). For 2026–2035, ten bias-corrected CMIP6 models add a median of 1.8 hot days per year (SSP2-4.5; up to 3.9), whereas the observed land-cover trend changes SUHI by only +0.015 K. Regional warming, not urban growth, thus drives the near-term change in heat risk, though its size is uncertain (−5 % to +31 % for the median city across models). The highest-risk cities are robust to the choice of climate model and index weights. Adding 10 percentage points of tree canopy to the hottest fifth of populated cells would reduce the residents above 5 K from 10.2 to 9.1 million.

**Keywords:** Urban heat island; Land surface temperature; Heat risk; Machine learning; Spatial cross-validation; CMIP6; Urban greening

---

## 1. Introduction

Heat waves are the weather hazard with the highest death toll in Europe. The summer of 2022 alone caused an estimated 61,000 heat-related deaths in Europe, about 8,000 of them in Germany (Ballester et al., 2023). In the 15 largest German cities, rising life expectancy has so far masked a growing share of heat-related deaths that is attributable to climate change (Huber et al., 2025). Cities add their own heat to regional heat waves: sealed surfaces, buildings and the lack of vegetation and water make urban surfaces several kelvin warmer than their surroundings during the day (Oke, 1982; Peng et al., 2012). Older residents are most at risk (Gasparrini et al., 2015), and Germany's population is ageing.

Urban heat has been mapped in many ways. Satellite land-surface temperature (LST) gives a spatially complete picture of the surface urban heat island (SUHI) and has been used to compare hundreds of cities worldwide (Peng et al., 2012; Clinton and Gong, 2013; Chakraborty and Lee, 2019) and in Europe (Schwarz et al., 2011; Schwaab et al., 2021), typically at 1 km (MODIS). At the street-block scale that matters for planning, heat-risk maps that combine hazard, exposure and sensitivity exist for single German cities or small groups of cities (e.g., Flemming, 2026; Rupp et al., 2026), usually static and built with city-specific data. The German Weather Service (DWD) publishes a national 1 km air-temperature heat island map (UHI-MAP), derived from land cover, without population or a future dimension.

Three things are missing. First, a consistent 100 m map for the whole large-city population, measured in the same way everywhere. Second, evidence that a statistical model of urban heat transfers to cities it was not trained on — a precondition for using it in scenarios or in cities without their own data. Random cross-validation of spatial data inflates skill (Roberts et al., 2017; Ploton et al., 2020), and city-level transfer is rarely tested. Third, an assessment of how much of the near-term change in heat risk comes from urban development and how much from regional warming, and how much greening could offset.

We address these gaps for all 78 German cities with at least 100,000 inhabitants. We ask:
1. How large is the daytime surface heat island at 100 m in each city, and who lives in the hottest places?
2. Can machine learning (XGBoost) and deep learning (U-Net) reproduce the heat island of a city they have never seen, and which urban features drive it?
3. How will heat risk change by around 2030 through regional warming and land-cover change, and how much could more tree canopy offset?

## 2. Data

| Data | Use | Resolution |
|---|---|---|
| Landsat 8/9 Collection 2 Level-2 (USGS, via Microsoft Planetary Computer) | surface temperature (`lwir11`), NDVI; Jun–Aug 2013–2025 | 30 m → 100 m |
| Zensus 2022 (Destatis) | residents, share aged 65+ | 100 m (EPSG:3035) |
| VG250 (BKG) | municipal boundaries | vector |
| ESA WorldCover 2021 (Zanaga et al., 2022) | land-cover shares | 10 m → 100 m |
| Esri/IO annual LULC 2017–2023 (Karra et al., 2021) | built and tree share, 2019–2023 trend | 10 m → 100 m |
| GHSL R2023A (European Commission JRC) | built surface 2020/2030, built volume 2020/2030, building height 2018 | 100 m |
| Copernicus DEM GLO-30 | elevation, slope | 30 m → 100 m |
| DWD Climate Data Center | annual hot days (Tmax ≥ 30 °C) and summer days (≥ 25 °C), 1991–2025 | 1 km |
| NEX-GDDP-CMIP6 (Thrasher et al., 2022) | daily Tmax, 10 models, historical, SSP2-4.5, SSP5-8.5 | 0.25° |
| DWD UHI-MAP v7 | daily-maximum air-temperature heat island, extra tropical nights, 2013–2024 (validation) | 1 km |

**Cities.** Municipalities with at least 100,000 residents in the Zensus 2022 grid: 78 cities with 26.2 million inhabitants. Each city is analysed on the 100 m Zensus grid within its boundary plus a 3 km ring.

## 3. Methods

### 3.1 Surface urban heat island

For each city and summer, all Landsat 8/9 scenes with less than 40 % cloud cover were read at 20 m, masked with the QA band (fill, cloud, dilated cloud, cirrus, cloud shadow, snow) and averaged to 100 m when at least half of the 20 m pixels were clear. Scenes with less than half of the city clear were dropped, leaving 3,813 scenes (median 48 per city, range 21–85).

The heat island depends critically on the reference. Our first version used any vegetated cell (NDVI > 0.4) in the 3 km ring. Its city ranking was driven by forest: cities surrounded by forest appeared to have strong heat islands, because forest is cooler than the cropland that surrounds most cities. We therefore used, per scene, cells outside the city with ≥ 80 % cropland and grassland and < 5 % built-up land or water in WorldCover, and with NDVI ≥ 0.5 in that scene, which excludes harvested dry fields. For 2 of the 3,813 scenes this left fewer than 200 cells, and a looser threshold (60 %) was used. Within each scene, reference LST was regressed on elevation (5–95 % trimmed; slope clipped to [−10, 0] K km⁻¹; median −4.5 K km⁻¹), and SUHI was computed as LST minus the reference at the cell's elevation. Per summer, the median SUHI per cell was taken; the mean over the 13 summers is the model target. The city ranking from the final reference correlated only weakly with the first version (Spearman 0.26) and strongly with a version without the NDVI filter (0.82).

A city's mean SUHI depends on how much forest or farmland lies within its limits. We therefore report the **population-weighted SUHI** (Zensus 2022 residents per cell) as the city metric.

### 3.2 Predictors

Twenty-nine predictors per cell (Supplementary Table S1):
- land-cover shares from WorldCover (tree, grass, crop, built, water, bare) and 300 m and 1 km means of tree, grass, built-up and water;
- built and tree share from Esri LULC 2023;
- GHSL built surface, built volume and building height, plus 1 km means of surface and volume;
- elevation relative to the city median, slope, distance to water and to green areas ≥ 10 ha;
- four city-level context variables, the same for every cell of a city: mean annual hot days and summer days 2013–2025 (DWD, at built-up cells), city elevation and log population.

The context variables let the model learn why the same urban form produces a larger heat island in some cities than in others.

### 3.3 Models and validation

- **XGBoost** (Chen and Guestrin, 2016): 800 trees, learning rate 0.05, depth 8, row and column subsampling 0.8; trained on 15,000 cells inside and 3,000 in the ring of each training city. Drivers are described with SHAP (Lundberg and Lee, 2017). A ridge regression on the same predictors is the linear baseline.
- **U-Net** (Ronneberger et al., 2015): four levels (24–192 channels), input of the standardised predictors plus a validity mask, trained on random 64 × 64 patches (6.4 km) with flips and a masked mean-squared error; early stopping on six of the training cities. The U-Net sees the spatial context of each cell, the tree model only through the neighbourhood means.
- **Validation:** all models use the same leave-city-out design — six folds of 13 cities, the test cities never seen in training, normalisation or early stopping. We report pooled R², RMSE and the R² within each city, and use the mean of XGBoost and U-Net as the final model.
- **External check:** UHI-MAP was compared with SUHI on 1 km blocks inside the cities that are at least half covered.

### 3.4 Scenarios for around 2030

- **Regional warming.** Annual hot and summer days were counted for 2013–2022 (historical to 2014, SSP2-4.5 after) and 2026–2035 under SSP2-4.5 and SSP5-8.5 in ten NEX-GDDP-CMIP6 models (ACCESS-CM2, CNRM-ESM2-1, EC-Earth3, GFDL-ESM4, IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, NorESM2-MM, UKESM1-0-LL), averaged over the 3 × 3 cells around each city. The change was added to the DWD observed climatology of the city (delta method); we report the ensemble median and the 10–90 % range.
- **Land cover.** The GHSL 2030 projection changes the built surface of the cities by only +0.2 %. We additionally extended the per-cell Esri LULC trend of built and tree share (linear fit 2019–2023 on 300 m smoothed shares, capped at ±0.3) to 2030. The 2017 and 2018 layers were excluded: they are identical to each other and shifted against 2019 by +2 % built share in every city, a product change rather than real development.
- **Tree canopy.** In the hottest fifth of the populated cells of each city, tree canopy was raised by 10 percentage points, over grass and cropland first and over sealed surface where no unbuilt land was left.
- **SUHI 2030** = observed SUHI + model(2030 state) − model(today), so that model error in today's map cancels. Using the 2030 hot days as a model input is reported only as a sensitivity test, because the effect of hot days on SUHI is learned across cities (space-for-time substitution).

### 3.5 Heat-risk index

Following the hazard–exposure–vulnerability concept of the IPCC, a heat-risk index was computed for every populated cell as H × E × S:
- hazard H = mean of scaled SUHI and scaled city hot days;
- exposure E = scaled log(1 + residents);
- sensitivity S = share of residents aged 65+.

Scales are fixed on today's distribution (1st–99th percentile over all populated cells), so 2030 values can exceed today's range. Population and age structure are held at 2022.

**Uncertainty and sensitivity.** The main index uses the ensemble-median change in hot days. To show the climate-model uncertainty, the 2030 index was recomputed with the change of each of the ten CMIP6 models; we report the 10th–90th percentile of the change in each city's index and the number of models that place a city among the ten with the highest risk. To test the design of the index, the 2030 city ranking was recomputed with a SUHI weight in the hazard of 0, 0.3, 0.7 and 1 instead of 0.5, without the age term and with linear instead of logarithmic population exposure, and compared with the main ranking (Spearman ρ, overlap of the top ten).

## 4. Results

### 4.1 Heat islands of 78 cities

The mean daytime SUHI in summer was 5.8 K at built-up cells and 4.5 K weighted by population (SD 0.7 K across cities; Fig. 1). The strongest population-weighted heat islands were in Hamm (6.0 K), Braunschweig (5.8 K), Düsseldorf (5.7 K), Salzgitter (5.6 K) and Wuppertal (5.6 K); the weakest in Heidelberg (2.6 K), Erlangen (2.9 K), Potsdam (2.9 K), Darmstadt (3.4 K) and Mainz (3.4 K). Within cities, the hottest places were industrial and logistics areas, large sealed sites such as Frankfurt airport, and dense inner-city blocks; rivers, parks and forests were at or below the reference. In total, 10.1 million of the 26.2 million residents live in cells more than 5 K warmer than the green land around their city.

City SUHI was *larger* where the regional climate is cooler and wetter: Spearman −0.45 with hot days and −0.43 with summer days (population-weighted SUHI; −0.59 and −0.58 at built-up cells), and +0.30 with latitude. City size and built-up share were not related to it (|ρ| < 0.05). This agrees with the global finding that daytime SUHI scales with the efficiency of convection over vegetated land, which is larger in humid climates (Manoli et al., 2019): in a dry, hot summer the rural reference also heats up, and the urban–rural contrast shrinks.

![**Fig. 1.** Mean summer daytime surface urban heat island (SUHI, 2013–2025) at 100 m in the six largest of the 78 cities. SUHI is land surface temperature minus that of green cropland and grassland outside the city, corrected for elevation. Grey: outside the city boundary or no clear observations.](submission/figures/fig1_suhi_cities.png){width=16cm}

### 4.2 Transfer to unseen cities

Both learned models reproduced the heat island of cities they had never seen (Table 1, Fig. 2).

**Table 1.** Leave-city-out skill over 1.34 million cells in 78 cities.

| Model | R² | RMSE (K) | MAE (K) | Median city R² | Best in |
|---|---|---|---|---|---|
| Ridge regression | 0.874 | 1.35 | 1.01 | 0.867 | – |
| XGBoost | 0.893 | 1.25 | 0.92 | 0.888 | 13 cities |
| U-Net | 0.888 | 1.28 | 0.94 | 0.891 | 12 cities |
| **Mean of XGBoost and U-Net** | **0.899** | **1.21** | **0.89** | **0.897** | **53 cities** |

The linear baseline already explained 87 % of the variance: most of the heat island follows the land-cover mix. The learned models reduced the error by 10 %, and their mean was the best model in 53 of 78 cities. The two models fail in different places: the U-Net was much better in Ludwigshafen (0.75 vs 0.59) and Regensburg (0.80 vs 0.61), cities with large industrial sites or unusual morphology, where seeing the spatial context helps. Seven cities had an ensemble R² below 0.8 (lowest: Ludwigshafen 0.69, Jena 0.70, Erfurt 0.71). The city context variables raised the pooled R² of XGBoost from 0.876 to 0.893 and the correlation between observed and predicted city means from −0.06 to 0.43; without them the model reproduces the pattern within a city but not the differences between cities.

![**Fig. 2.** Leave-city-out skill for each of the 78 cities: R² within the city for XGBoost, the U-Net and their mean. Every city was predicted by models that had not seen it in training, normalisation or early stopping.](submission/figures/fig2_cv_cities.png){width=16cm}

### 4.3 Drivers

Built-up share within 300 m was by far the most important predictor (mean |SHAP| 1.31 K), followed by tree cover (Esri LULC, 0.66 K; WorldCover within 300 m, 0.45 K), built surface (0.35 K) and the city's hot days (0.25 K; Supplementary Fig. S1). The neighbourhood scale (300 m) mattered more than the cell itself, consistent with the horizontal mixing of heat between neighbouring blocks.

### 4.4 Agreement with the DWD air-temperature heat island

At 1 km, SUHI correlated with the UHI-MAP daily-maximum air-temperature heat island with Spearman ρ = 0.64 (13,417 blocks; median within-city ρ 0.65; between cities 0.51; Fig. 3), and with the additional tropical nights with ρ = 0.56. The air-temperature heat island is about seven times smaller than the surface one (city median 0.7 K vs 4.5 K), as expected for daytime surface versus near-surface air temperature. Both products depend on land cover, so the agreement supports the spatial pattern but is not a fully independent test.

![**Fig. 3.** SUHI against the DWD UHI-MAP daily-maximum air-temperature heat island (2013–2024) on 1 km blocks inside the cities (n = 13,417; Spearman ρ = 0.64).](submission/figures/fig3_validation_uhimap.png){width=16cm}

### 4.5 Heat risk around 2030

Climate dominates the change. Over the 78 cities, the ten-model ensemble median adds 1.8 hot days per year under SSP2-4.5 for 2026–2035 relative to 2013–2022 (city range +0.4 to +3.9), raising the median city from 13.1 observed hot days (DWD, 2013–2025) to 14.9; under SSP5-8.5 the median change is +2.3 days (−0.3 to +5.2). The two scenarios barely diverge this early in the century, and the model spread is large (ensemble p10–p90 of the mean city change −1.0 to +6.4 days under SSP2-4.5). The largest increases fall in the Upper Rhine valley (Mannheim, Ludwigshafen and Karlsruhe +3.7 to +3.9 days), which already has the most hot days.

Land-cover change adds almost nothing. The GHSL built-up projection to 2030 changes the population-weighted SUHI by −0.004 K and the observed 2019–2023 Esri land-cover trend by +0.015 K (mean over cities). Local effects can be larger where cities are building on their edges (Jena +0.16 K, Saarbrücken +0.12 K, Würzburg +0.11 K; Fig. 4), but nowhere does the trend move a city's mean by more than 0.2 K. The number of residents living in cells more than 5 K warmer than their surroundings rises only from 10.12 to 10.19 million.

Targeted canopy helps locally, but cannot offset the climate signal. Adding 10 percentage points of tree canopy to the hottest fifth of populated cells (8,369 ha in total, about 107 ha per city) lowers the population-weighted SUHI by 0.17 K on average (city range −0.11 to −0.20 K) and the treated cells themselves by 0.4 K (population-weighted), and reduces the residents above 5 K to 9.13 million (−1.0 million). The effect was negative in every city. Because the heat-risk index weights surface heat and hot days equally, the city-level index falls by only 1.1 % (0.5–2.2 %) with greening, while the climate change raises it by 8.6 % (median; 3.3–16.6 %) under SSP2-4.5 and 11.1 % under SSP5-8.5.

The ranking is stable. The 2030 heat-risk ranking correlates with today's at Spearman 0.99; the cities with the highest risk remain Mannheim, Ludwigshafen, Jena, Karlsruhe, Halle (Saale), Magdeburg, Dresden and Nürnberg (Fig. 5; all cities in Supplementary Table S2). Changing the city hot days as a model predictor (the context variable) changed SUHI with an inconsistent sign (mean −0.17 K, SD 0.27 K); because this is a space-for-time relation between cities rather than a physical response, we report it only as a sensitivity and keep SUHI fixed under climate change in the index.

![**Fig. 4.** Mannheim, the city with the highest heat risk: SUHI today (left), change by 2030 from the observed 2019–2023 land-cover trend (middle), and effect of adding 10 percentage points of tree canopy to the hottest fifth of populated cells (right).](submission/figures/fig4_change_mannheim.png){width=16cm}

![**Fig. 5.** The 25 cities with the highest heat risk in 2030. Left: annual hot days (Tmax ≥ 30 °C) observed 2013–2025 and projected for 2026–2035 (ensemble median of ten CMIP6 models, delta method). Right: population-weighted heat-risk index today, in 2030 under SSP2-4.5, and in 2030 with additional tree canopy.](submission/figures/fig5_cities_2030.png){width=16cm}

### 4.6 Uncertainty and sensitivity

The climate models disagree strongly on the size of the change by 2030 (Fig. 6, left). For the median city, the change in heat risk under SSP2-4.5 ranges from −5 % (10th percentile of the models) to +31 % (90th percentile), and the change in hot days from −1.0 to +6.6 days. In only 30 of 78 cities do at least eight of ten models project more hot days (37 under SSP5-8.5). The near-term direction is therefore likely but not certain, and the size of the change is uncertain by a factor of several. The group of cities with the highest risk is robust, however: Mannheim, Ludwigshafen, Karlsruhe, Jena, Halle (Saale) and Nürnberg are among the top ten under all ten models, and Magdeburg and Dresden under nine.

The ranking is also robust to the design of the index as long as hot days are part of the hazard (Fig. 6, right). With a SUHI weight between 0 and 0.7 the ranking correlates with the main index at ρ = 0.90–0.99, and 8–10 of the top ten cities stay the same. A hazard based on SUHI alone gives an unrelated ranking (ρ = −0.06; top five Rostock, Halle, Chemnitz, Magdeburg, Braunschweig), because city SUHI is larger where there are fewer hot days (Section 4.1). Removing the age term or using linear population exposure keeps the overall ranking (ρ = 0.91) but changes half of the top ten: without age, younger cities such as Offenbach and Frankfurt move up; with linear exposure, Berlin enters the top five. Between cities, the index is therefore mainly a ranking of regional heat and of the age of the population; within a city, the SUHI map decides where the risk is concentrated.

![**Fig. 6.** Uncertainty and sensitivity of the 2030 heat-risk index. Left: change in the index of the 25 highest-risk cities with the hot-days change of each of the ten CMIP6 models (dot: median, bar: 10th–90th percentile; label: number of models placing the city in the top ten). Right: rank correlation of alternative index designs with the main index and overlap of the top ten cities.](submission/figures/fig6_robustness.png){width=16cm}

## 5. Discussion

**A consistent map is a prerequisite for comparison.** Our first, conventional reference ranked cities mostly by the forest around them. Heat-island rankings of cities, and the policy attention they attract, therefore depend on choices that are rarely reported. Using a green agricultural reference, an elevation correction per scene and a population-weighted city metric produced a ranking that is related to climate in the way physical theory predicts.

**Machine learning transfers between cities.** With 78 cities and grouped validation, we showed that a model trained on other cities reproduces a city's heat island with a median R² of 0.90. This makes such models usable for scenario analysis and for smaller cities without dedicated campaigns. The U-Net did not beat the tree model on average but failed in different cities, and the mean of both was the most robust — the same pattern the author found for forest-loss forecasting (Oihi, 2026).

**Climate, not urban growth, drives near-term change.** German cities are growing slowly and mostly inwards; both GHSL and the observed LULC trend imply very small changes in the surface heat island by 2030. Over the same period, regional warming adds several hot days per year. Planning that focuses only on new development misses most of the change in heat exposure; the existing city must be adapted.

**Greening helps where it is targeted.** Adding canopy where it is hottest lowered the heat island of the treated cells by 0.4 K on average and by more than 0.8 K in 5 % of them, and reduced the number of residents in the hottest cells by about one million. This is consistent with European estimates of the cooling effect of urban trees (Schwaab et al., 2021; Marando et al., 2022) and with health-impact studies that link more tree cover to fewer heat deaths (Iungman et al., 2023). Where the hottest cells have no unbuilt land, canopy must replace sealed surface — the most difficult measure in practice.

**Limitations.**
- **Surface, not air, temperature, and daytime only.** Landsat passes at about 10:30 local time; night-time heat, which matters most for health, is not observed. The UHI-MAP comparison shows that the patterns are related but not identical.
- **Context effects are learned across cities.** The negative effect of hot days on SUHI is a cross-sectional relationship; we therefore do not use it to project SUHI under warming and keep it as a sensitivity test.
- **Scenario simplicity.** Land-cover change is a trend extrapolation, the canopy scenario is a what-if without costs or feasibility, and population and age are held at 2022. A national ageing factor would scale all cities alike and not change the ranking; district-level projections would refine it.
- **Index design and climate-model spread.** The index weights are a choice; the ranking is robust for SUHI weights up to 0.7 but depends on including hot days and the age term (Section 4.6). The ten CMIP6 models disagree on the size of the near-term change in hot days, so the 2030 values should be read with their range, not as a forecast.
- **Census perturbation.** Zensus 100 m counts are perturbed for confidentiality; small counts are noisy, city sums are not affected.

## 6. Conclusions

We provide the first consistent 100 m map of the summer daytime surface heat island and heat risk for all 78 large German cities, with a model that transfers to unseen cities (R² 0.90) and a 2030 scenario. About 10 million residents live in places more than 5 K warmer than the green land around their city. By 2030, regional warming rather than urban growth drives the change in heat risk, and targeted tree canopy can offset part of it. The maps, code and an interactive viewer are openly available to support local heat-action planning.

## CRediT authorship contribution statement

**Ayoub Oihi:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.

## Declaration of competing interest

The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Data availability

Code (MIT licence), city-level results, per-city scenario tables and the 300 dpi figures are available at https://github.com/ayouboihi/urban-heat-2030; an interactive map of all 78 cities is at https://ayouboihi.github.io/urban-heat-2030/. All input data are openly available from the providers listed in Section 2; Landsat, ESA WorldCover, Esri LULC, Copernicus DEM and NEX-GDDP-CMIP6 were accessed through Microsoft Planetary Computer. The repository will be archived with a DOI on Zenodo on acceptance.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author used Claude (Anthropic) to assist with writing and debugging the analysis code and with drafting and editing the manuscript text. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

## References

Ballester, J., Quijal-Zamorano, M., Méndez Turrubiates, R.F., Pegenaute, F., Herrmann, F.R., Robine, J.M., Basagaña, X., Tonne, C., Antó, J.M., Achebak, H., 2023. Heat-related mortality in Europe during the summer of 2022. Nat. Med. 29, 1857–1866. https://doi.org/10.1038/s41591-023-02419-z.

Chakraborty, T., Lee, X., 2019. A simplified urban-extent algorithm to characterize surface urban heat islands on a global scale and examine vegetation control on their spatiotemporal variability. Int. J. Appl. Earth Obs. Geoinf. 74, 269–280. https://doi.org/10.1016/j.jag.2018.09.015.

Chen, T., Guestrin, C., 2016. XGBoost, in: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, New York, pp. 785–794. https://doi.org/10.1145/2939672.2939785.

Clinton, N., Gong, P., 2013. MODIS detected surface urban heat islands and sinks: Global locations and controls. Remote Sens. Environ. 134, 294–304. https://doi.org/10.1016/j.rse.2013.03.008.

Flemming, L., 2026. Sozialräumliche Ungleichheit der Hitzebelastung in Tübingen – Risikokartierung als Grundlage kommunaler Anpassungsstrategien. WISTA – Wirtsch. Stat. 78 (2), 78–90.

Gasparrini, A., Guo, Y., Hashizume, M., Lavigne, E., Zanobetti, A., Schwartz, J., Tobias, A., Tong, S., Rocklöv, J., Forsberg, B., Leone, M., De Sario, M., Bell, M.L., Guo, Y.L., Wu, C., Kan, H., Yi, S., de Sousa Zanotti Stagliorio Coelho, M., Saldiva, P.H.N., Honda, Y., Kim, H., Armstrong, B., 2015. Mortality risk attributable to high and low ambient temperature: a multicountry observational study. Lancet 386, 369–375. https://doi.org/10.1016/S0140-6736(14)62114-0.

Huber, V., Breitner-Busch, S., Feldbusch, H., Frieler, K., He, C., Matthies-Wiesler, F., Mengel, M., Zhang, S., Peters, A., Schneider, A., 2025. Improvements in life expectancy mask rising trends in heat-related excess mortality attributable to climate change. Nat. Commun. 16, 11632. https://doi.org/10.1038/s41467-025-66681-0.

Iungman, T., Cirach, M., Marando, F., Pereira Barboza, E., Khomenko, S., Masselot, P., Quijal-Zamorano, M., Mueller, N., Gasparrini, A., Urquiza, J., Heris, M., Thondoo, M., Nieuwenhuijsen, M., 2023. Cooling cities through urban green infrastructure: a health impact assessment of European cities. Lancet 401, 577–589. https://doi.org/10.1016/S0140-6736(22)02585-5.

Karra, K., Kontgis, C., Statman-Weil, Z., Mazzariello, J.C., Mathis, M., Brumby, S.P., 2021. Global land use / land cover with Sentinel 2 and deep learning, in: 2021 IEEE International Geoscience and Remote Sensing Symposium IGARSS. IEEE, pp. 4704–4707. https://doi.org/10.1109/IGARSS47720.2021.9553499.

Lundberg, S.M., Lee, S.-I., 2017. A unified approach to interpreting model predictions, in: Advances in Neural Information Processing Systems 30. Curran Associates, pp. 4765–4774.

Manoli, G., Fatichi, S., Schläpfer, M., Yu, K., Crowther, T.W., Meili, N., Burlando, P., Katul, G.G., Bou-Zeid, E., 2019. Magnitude of urban heat islands largely explained by climate and population. Nature 573, 55–60. https://doi.org/10.1038/s41586-019-1512-9.

Marando, F., Heris, M.P., Zulian, G., Udías, A., Mentaschi, L., Chrysoulakis, N., Parastatidis, D., Maes, J., 2022. Urban heat island mitigation by green infrastructure in European Functional Urban Areas. Sustain. Cities Soc. 77, 103564. https://doi.org/10.1016/j.scs.2021.103564.

Oihi, A., 2026. forest-risk-germany: National one-year-ahead forecast of forest canopy loss in Germany [software]. GitHub. https://github.com/ayouboihi/forest-risk-germany (accessed 17 December 2026).

Oke, T.R., 1982. The energetic basis of the urban heat island. Q. J. R. Meteorol. Soc. 108, 1–24. https://doi.org/10.1002/qj.49710845502.

Peng, S., Piao, S., Ciais, P., Friedlingstein, P., Ottle, C., Bréon, F., Nan, H., Zhou, L., Myneni, R.B., 2012. Surface Urban Heat Island Across 419 Global Big Cities. Environ. Sci. Technol. 46, 696–703. https://doi.org/10.1021/es2030438.

Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A., Gourlet-Fleury, S., Pélissier, R., 2020. Spatial validation reveals poor predictive performance of large-scale ecological mapping models. Nat. Commun. 11, 4540. https://doi.org/10.1038/s41467-020-18321-y.

Roberts, D.R., Bahn, V., Ciuti, S., Boyce, M.S., Elith, J., Guillera‐Arroita, G., Hauenstein, S., Lahoz‐Monfort, J.J., Schröder, B., Thuiller, W., Warton, D.I., Wintle, B.A., Hartig, F., Dormann, C.F., 2017. Cross‐validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913–929. https://doi.org/10.1111/ecog.02881.

Ronneberger, O., Fischer, P., Brox, T., 2015. U-Net: Convolutional Networks for Biomedical Image Segmentation, in: Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015, Lecture Notes in Computer Science, vol. 9351. Springer, Cham, pp. 234–241. https://doi.org/10.1007/978-3-319-24574-4_28.

Rupp, S., Leichtle, T., Beck, C., Hiete, M., 2026. Where heat adaptation is needed most - An open-source approach to developing a transferable heat risk index for urban planning. Urban Clim. 65, 102769. https://doi.org/10.1016/j.uclim.2025.102769.

Schwaab, J., Meier, R., Mussetti, G., Seneviratne, S., Bürgi, C., Davin, E.L., 2021. The role of urban trees in reducing land surface temperatures in European cities. Nat. Commun. 12, 6763. https://doi.org/10.1038/s41467-021-26768-w.

Schwarz, N., Lautenbach, S., Seppelt, R., 2011. Exploring indicators for quantifying surface urban heat islands of European cities with MODIS land surface temperatures. Remote Sens. Environ. 115, 3175–3186. https://doi.org/10.1016/j.rse.2011.07.003.

Thrasher, B., Wang, W., Michaelis, A., Melton, F., Lee, T., Nemani, R., 2022. NASA Global Daily Downscaled Projections, CMIP6. Sci. Data 9, 262. https://doi.org/10.1038/s41597-022-01393-4.

[dataset] Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M., Herold, M., Tsendbazar, N., Xu, P., Ramoino, F., Arino, O., 2022. ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221.
