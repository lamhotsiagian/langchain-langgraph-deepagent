# Fraud Engine Overview

Fraud engine overview: every payment is scored 0-100 by the risk model. Scores above 80 hard-decline, 50-80 route to manual review, below 50 auto-approve. Velocity rules add +15 if a card attempts more than 5 payments in 10 minutes.