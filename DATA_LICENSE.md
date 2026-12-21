# Data and third-party assets

The adapted AUTOBAHN automobile database in `database.sql` (including its catalog records and derived fields) is made available under the Open Database License (ODbL) v1.0: https://opendatacommons.org/licenses/odbl/1-0/ .

Catalog source: **gor3a/vehicle-makes-models**, release v1.0.3, https://github.com/gor3a/vehicle-makes-models/releases/tag/v1.0.3 . Its upstream make/model/generation/engine data source is **AutoEvolution**, https://www.autoevolution.com/ . Upstream license notice: https://github.com/gor3a/vehicle-makes-models/blob/main/LICENSE-DATA .

Changes: selection of 200 versions from six makes; translation, normalization, selected additional manufacturer-sourced facts and corrections, descriptive passages, and generated embeddings. Individual source URLs and notes are stored in the database; values may be incomplete or inconsistent and were not all independently verified. Third-party individual contents remain subject to their applicable rights. No rights in third-party names and marks are claimed.

Photographs: see `static/images/ATTRIBUTION.txt` and the site footer for authors, source links and Creative Commons licenses. The model `intfloat/multilingual-e5-small` is linked in the README and is not distributed in this source repository.

The ODbL notice applies to the adapted database, not to the application source code or individual photos.
