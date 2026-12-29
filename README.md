# SentinelFraud

Gives each payment a risk score and raises a flag when it is too high.

<img src=".github/assets/poster.svg" width="100%" alt="SentinelFraud. Gives each payment a risk score and raises a flag when it is too high. Payments arrive one by one in a stream. A model scores them with the history of the customer. If it fails, fixed rules take over. A risky payment appears at once on the dashboard.">

## How it works

1. Payments arrive one by one in a stream.
2. A model scores them with the history of the customer. If it fails, fixed rules take over.
3. A risky payment appears at once on the dashboard.

## What is inside

- Payment generator to try it without real data
- Scoring service with an XGBoost model and a rules backup
- Training pipeline, live dashboard, Prometheus figures

## Good to know

It runs on generated payments. It has never been used on real ones.

## Run it

```bash
docker compose up -d        # Kafka, Redis and services
npm install
npm run dev                 # dashboard
```

These commands come from the project files. They have not been tested again for this page.

## Built with

Kafka, Redis, FastAPI, XGBoost, Next.js, Socket.IO.

---

Made by [Selma Haci](https://github.com/selmahacii).
