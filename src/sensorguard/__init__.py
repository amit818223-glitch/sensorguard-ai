"""SensorGuard AI: Multivariate Sensor Fault Detection & Diagnosis."""

__version__ = "0.1.0"

SENSOR_COLUMNS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

FAULT_CLASSES = [
    "healthy",
    "spike",
    "drift",
    "stuck_at",
    "bias",
    "noise",
    "dropout",
]
