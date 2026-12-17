# Ismaili AI

## Project overview
AI-assisted renovation planning, wall measurement,
material estimation and workforce recommendation.

## Implemented modules

### Material estimation

- Physical area = gross area - windows - doors
- Billing area = gross area - windows larger than 3 m2
- Material quantity = physical area * consumption per m2
- Packages = ceil(quantity / package size)
- Material cost = packages * package price

Example: 138 m2 * 3.75 kg/m2 = 517.5 kg of adhesive.
With 25 kg packages, 21 packages are required.

### Workforce recommendation

Weighted Scoring combines speed, quality and experience.

Balanced score:
0.45 * normalized speed +
0.45 * normalized quality +
0.10 * normalized experience.

The calendar module checks existing assignments and
allows workers to join a project after becoming available.

Labor cost = sum of each worker's assigned days * daily wage.

### Image measurement experiments

- Depth Anything V2
- 3D reconstruction and RANSAC plane detection
- Single View Metrology and geometric optimization

Single View Metrology is the selected approach for further
development. Manual corner selection was used for testing.

Structured3D: 76 projected geometric candidates.
ZInD: three manually assisted real-image cases.
In the repeated ZInD test, two of three cases achieved
area errors within 9% for both wall and window.

Automatic detection and general real-photo accuracy
remain to be validated.

## Run the current prototypes

python database.py

python -m streamlit run materials_app.py

python -m streamlit run workers_app_calendar.py

The database contains demonstration data.
Large datasets are excluded from Git.

## Remaining work

- Automatic wall, window and door detection
- Camera calibration and measurement validation
- Machine learning for workforce recommendation
- Integration and final system testing
