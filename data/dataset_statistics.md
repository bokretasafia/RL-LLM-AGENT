# RL Customer Support Dataset — Statistics

> Generated automatically by `merge_and_stats.py`

## 1. Overview

| Metric | Value |
|--------|-------|
| Total scenarios (after dedup) | **690** |
| Source files merged | **6** |
| Duplicates removed | **0** |
| Unique issue types | **11** |
| Slot completeness after `ask_info` | **690/690** (100%) |

## 2. Scenarios per Source File

| File | Scenarios Added |
|------|----------------|
| `member_1.json` | 100 |
| `member_2.json` | 100 |
| `rl_scenarios (3).json` | 100 |
| `rl_scenarios_batch2.json` | 100 |
| `rl_scenarios_batch3.json` | 100 |
| `missing_scenarios.json` | 190 |

## 3. Distribution by Issue Type

| Issue Type | Count | % |
|------------|-------|---|
| `shipping_damage` | 100 | 14.5% |
| `billing_error` | 100 | 14.5% |
| `technical_support` | 100 | 14.5% |
| `delivery_issue` | 60 | 8.7% |
| `account_access` | 55 | 8.0% |
| `product_defect` | 50 | 7.2% |
| `refund_request` | 50 | 7.2% |
| `response_delay` | 50 | 7.2% |
| `fraud_report` | 45 | 6.5% |
| `account_management` | 45 | 6.5% |
| `product_inquiry` | 35 | 5.1% |

## 4. Sentiment Distribution

| Sentiment | Count | % |
|-----------|-------|---|
| `neutral` | 181 | 26.2% |
| `frustrated` | 222 | 32.2% |
| `angry` | 169 | 24.5% |
| `very_angry` | 118 | 17.1% |

## 5. Sentiment by Issue Type

| Issue Type | neutral | frustrated | angry | very_angry |
|------------|---|---|---|---|
| `delivery_issue` | 14 | 18 | 12 | 16 |
| `shipping_damage` | 0 | 37 | 34 | 29 |
| `fraud_report` | 0 | 0 | 25 | 20 |
| `account_access` | 18 | 15 | 12 | 10 |
| `account_management` | 20 | 15 | 4 | 6 |
| `billing_error` | 34 | 38 | 21 | 7 |
| `product_defect` | 0 | 24 | 18 | 8 |
| `technical_support` | 31 | 38 | 19 | 12 |
| `refund_request` | 15 | 20 | 10 | 5 |
| `product_inquiry` | 35 | 0 | 0 | 0 |
| `response_delay` | 14 | 17 | 14 | 5 |

## 6. Terminal Actions (done_conditions=true)

| Action | Scenarios where it terminates |
|--------|-------------------------------|
| `resolve` | 690 |
| `escalate` | 690 |
| `end_chat` | 690 |

## 7. Per-File Issue Breakdown

**`member_1.json`**

| Issue Type | Count |
|------------|-------|
| `delivery_issue` | 60 |
| `shipping_damage` | 40 |

**`member_2.json`**

| Issue Type | Count |
|------------|-------|
| `account_access` | 55 |
| `account_management` | 35 |
| `fraud_report` | 10 |

**`rl_scenarios (3).json`**

| Issue Type | Count |
|------------|-------|
| `billing_error` | 55 |
| `fraud_report` | 35 |
| `shipping_damage` | 10 |

**`rl_scenarios_batch2.json`**

| Issue Type | Count |
|------------|-------|
| `product_defect` | 50 |
| `technical_support` | 40 |
| `account_management` | 10 |

**`rl_scenarios_batch3.json`**

| Issue Type | Count |
|------------|-------|
| `refund_request` | 50 |
| `product_inquiry` | 35 |
| `technical_support` | 10 |
| `response_delay` | 5 |

**`missing_scenarios.json`**

| Issue Type | Count |
|------------|-------|
| `shipping_damage` | 50 |
| `technical_support` | 50 |
| `response_delay` | 45 |
| `billing_error` | 45 |

## 8. Slot Coverage per Issue Type

| Issue Type | Required Slots | Covered after `ask_info` | Coverage % |
|------------|---------------|--------------------------|------------|
| `delivery_issue` | `order_id`, `delivery_date`, `address`, `carrier` | 60/60 | 100% |
| `shipping_damage` | `order_id`, `item_name`, `damage_description`, `photo_provided` | 100/100 | 100% |
| `billing_error` | `account_id`, `charge_amount`, `charge_date`, `transaction_id` | 100/100 | 100% |
| `fraud_report` | `account_id`, `incident_date`, `unauthorized_amount`, `account_secured` | 45/45 | 100% |
| `account_access` | `account_email`, `account_id`, `verification_method`, `lockout_reason` | 55/55 | 100% |
| `account_management` | `account_id`, `current_plan`, `requested_change`, `effective_date` | 45/45 | 100% |
| `product_defect` | `order_id`, `item_name`, `defect_description`, `purchase_date` | 50/50 | 100% |
| `technical_support` | `product_name`, `error_message`, `platform`, `steps_to_reproduce`, `severity` | 100/100 | 100% |
| `refund_request` | `order_id`, `purchase_date`, `refund_reason`, `refund_amount` | 50/50 | 100% |
| `product_inquiry` | `product_name`, `specific_feature`, `use_case` | 35/35 | 100% |
| `response_delay` | `ticket_id`, `original_issue`, `wait_days` | 50/50 | 100% |

## 9. Sample Scenario IDs

First 10 scenario IDs in merged dataset:

```
del_001
del_002
del_003
del_004
del_005
del_006
del_007
del_008
del_009
del_010
```

Last 10 scenario IDs:

```
bill_091
bill_092
bill_093
bill_094
bill_095
bill_096
bill_097
bill_098
bill_099
bill_100
```
