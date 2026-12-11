# Initial Data and Model Results as json

- Model 1 is from the 11/11 presentation. Model 2 was presented on 12/2 and Model 3 is the latest iterations after making the changes from 11/23 and 12/2.
- Results are only for four Vienna test districts: Favoriten, Innere Stadt, Mariahilf, and Simmering.

# Files

- gip_walk_network_vienna_labelled: Vienna data but labeled if the models found the routes
- missing_paths_vienna: only the filtered paths (see earlier presentations)
- missing_paths_vienna_labelled: the above but labeled if the models found them and what rank
- gip_links_found_by_models.geojson: model results only
- model1_results, model2_results, model3_results : First 1000 results
- model1_drawn_routes, model2_drawn_routes, model3_drawn_routes (.geojson): the same results drawn along the paths in the aerial photo

## Columns added

  - osmStatus: missing (OSM has no line), notWalkable (OSM has it but private), inOsm
  - missingPathId: 
  - inTestArea: yes/no
  - inModel1, inModel2, inModel3: yes/no
  - mdodel1Rank, model2Rank, model3Rank: ranking how likely it is to be correct
  - foundBy: lists which models detected the route/found it 
  - model: 1/2/3
  - rank, score
  - hit: 1 if it was correct on a missing path
  - status: missing_from_osm, osm_not_routable, osm_has_it or not_official (false alarm)