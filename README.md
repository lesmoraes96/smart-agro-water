# Smart Agro Water

Serverless prototype for **predictive irrigation**. It collects soil and weather readings from an IoT device, trains a small LSTM model on the last 24 hours of data, combines the forecast with a weather-service forecast, and decides whether and for how long to open an irrigation solenoid.

> Prototype code written for AWS Lambda. It is not production-ready; see the limitations below.

## How it works

```
IoT device (HTTP) ──► import_data.py ──► DynamoDB (TabelaMedicoes)
                                              │
                          generate_csv.py ◄───┤──► S3 (CSV export)
                                              │
                          process_data.py ◄───┘
                              │  LSTM forecast (soil moisture, pressure,
                              │  temperature, humidity) + weather forecast
                              ▼
                       irrigation decision ──► HTTP POST to the device (solenoid)
```

| File | Role |
|---|---|
| `import_data.py` | Lambda that reads the device's current sensor values over HTTP and stores them in DynamoDB with an execution timestamp (UTC-3). |
| `generate_csv.py` | Lambda that exports measurements between two dates from DynamoDB to a CSV file in S3. |
| `process_data.py` | Lambda that loads the last 24 h of measurements, trains an LSTM (two stacked layers of 50 units with dropout, 30-step window, 50 epochs), merges the prediction with a forecast from weatherapi.com, and opens the solenoid when predicted soil moisture falls below the configured threshold. Irrigation time is computed from soil density, area, depth, moisture gap and flow rate. |

## Configuration

Nothing sensitive is stored in the repository. Set these environment variables on the Lambda functions:

| Variable | Used by | Meaning |
|---|---|---|
| `DEVICE_BASE_URL` | `import_data.py`, `process_data.py` | Base URL of the IoT device, for example `http://<host>:<port>` |
| `WEATHER_API_KEY` | `process_data.py` | API key for weatherapi.com |

AWS access comes from the Lambda execution role (DynamoDB and S3 permissions).

The processing Lambda expects an event with the thresholds and field data: `LimiteUmidadeSolo`, `LimiteUmidade`, `LimitePressao`, `LimiteTemperatura`, `DensidadeSolo`, `AreaPlantacao`, `ProfundidadeSolo`, `VazaoIrrigacao`, `QuantidadeIrrigadores`. `generate_csv.py` expects `DataInicio` and `DataFim` (`YYYY-MM-DD HH:MM:SS`).

## Known limitations

- The model is retrained on every invocation from a single day of data and evaluated only on the training split, so the forecast quality is not validated.
- The decision rules are heuristic; the thresholds and units are not documented in the code.
- No automated tests, no infrastructure-as-code, and the code comments and log messages are in Portuguese.
- A weather API key was committed in earlier versions of this repository and remains in the Git history; it must be considered compromised and revoked.

## Next steps

Deploy with Terraform or SAM, add unit tests for the irrigation-time and decision functions, and persist the trained model instead of retraining per call.
