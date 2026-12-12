# Orientation Optimiser

ML-based build orientation optimizer for metal 3D printing (SLM/DMLS).
Give it an STL file and it recommends the best orientations, with fewer
overhangs and a stable flat base.

## How it works
1. Geometry engine finds flat surfaces and overhangs (Trial.py)
2. An XGBoost model scores 200 candidate directions instantly
3. The top 5 distinct orientations are verified with real raycasting
4. They are ranked by flat base first, then base contact area
5. An interactive HTML page lets you click and preview each option

## Install
pip install -r requirements.txt

## Run
python predict_and_export_top5.py --analyzer-path Trial.py --model orientation_scorer.json --file your_part.stl --out-dir ./oriented_output --top-k 5

Open the generated .html file in a browser to preview the options.

## Results
Cross-validation: R2 about 0.91, Spearman about 0.86
Trained on about 222k samples from about 1,500 meshes.

## Limitations
Trained on a limited mesh set, so unusual geometries may give weaker predictions.