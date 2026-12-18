# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "seaborn",
# ]
# ///
# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #Import Libraries

# COMMAND ----------

# DBTITLE 1,Install seaborn
# MAGIC %pip install seaborn

# COMMAND ----------

import pandas as pd ##loads pandas, the main library for working with the data set
import numpy as np ## loads numpy, which handles numbers and mathemetics

import matplotlib.pyplot as plt ## loads matplotlib, which is the library for drawing charts
import seaborn as sns ## loads seaborn, makes nicer looking charts with less code

sns.set_style("whitegrid") ##sets every chart you draw to a white background with light grid lines, so you don't have to format each one.

pd.set_option("display.max_columns", None) ##tells pandas to show all columns when you print a table. By default it hides the middle ones with ... if there are many.

# COMMAND ----------

# MAGIC %md
# MAGIC # Load Data

# COMMAND ----------



transactions = spark.table("bright_freshmart_case_study.freshmart.transactions").toPandas()

stores = spark.table("bright_freshmart_case_study.freshmart.stores").toPandas()

stockouts = spark.table("bright_freshmart_case_study.freshmart.stockouts").toPandas()

display(transactions.shape)
display(stores.shape)
display(stockouts.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC #checking structure
# MAGIC

# COMMAND ----------

transactions.info()

# COMMAND ----------

stores.info()

# COMMAND ----------

stockouts.info()

# COMMAND ----------

# MAGIC %md
# MAGIC # Convert Date Column

# COMMAND ----------

transactions['transaction_date'] = pd.to_datetime(
    transactions['transaction_date']
)

##Check:
transactions['transaction_date'].min(), transactions['transaction_date'].max()

# COMMAND ----------

# MAGIC %md
# MAGIC # Create Month Field

# COMMAND ----------

transactions['month'] = (
    transactions['transaction_date']
    .dt.to_period('M')
)

##Check:
transactions[['transaction_date', 'month']].head()

# COMMAND ----------

# MAGIC %md
# MAGIC # Monthly Performance Summary
# MAGIC

# COMMAND ----------

##This code builds a monthly summary table: it takes every transaction, groups them by month, and calculates four numbers for each month.

monthly_summary = (
    transactions
    .groupby('month')
    .agg(
        transactions=('transaction_id', 'count'),
        revenue=('basket_value_zar', 'sum'),
        avg_basket_value=('basket_value_zar', 'mean'),
        avg_items=('num_items', 'mean')
    )
    .reset_index()
)
monthly_summary

##The result is one row per month, with columns: month, transactions, revenue, avg_basket_value, avg_items.

# COMMAND ----------

##Round off numbers for easier read to 2 decimal places

monthly_summary['revenue'] = pd.to_numeric(monthly_summary['revenue']).round(2)
monthly_summary['avg_basket_value'] = (
    pd.to_numeric(monthly_summary['avg_basket_value'])
    .round(2)
)
monthly_summary['avg_items'] = (
    monthly_summary['avg_items']
    .round(2)
)

monthly_summary

# COMMAND ----------

# DBTITLE 1,Display monthly summary
display(monthly_summary.assign(month=monthly_summary['month'].astype(str)))

# COMMAND ----------

# MAGIC %md
# MAGIC # Visualization

# COMMAND ----------

plt.figure(figsize=(12,6))

sns.lineplot(
    data=monthly_summary,
    x=monthly_summary['month'].astype(str),
    y='avg_basket_value',
    marker='o',
    linewidth=3,
    color='#2E86C1'
)

plt.title(
    'Average Basket Value by Month',
    fontsize=16,
    fontweight='bold'
)

plt.xlabel('Month')
plt.ylabel('Average Basket Value (ZAR)')

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC The above graph shows a steady fall in average basket value throughout 2025.
# MAGIC While customer transactions remain relatively stable, the average amount spent per transaction decreases over time. This suggests that customers may be buying fewer items.

# COMMAND ----------

# MAGIC %md
# MAGIC # Stakeholders and Hypothesis

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ### H1: Customer Spending Behaviour Has Changed
# MAGIC
# MAGIC Customers may be purchasing fewer items per visit due to economic pressure, budget constraints, or changes in shopping habits.
# MAGIC
# MAGIC Evidence supporting this hypothesis:
# MAGIC
# MAGIC - Average basket value declines over time.
# MAGIC - Average number of items per basket declines over time.
# MAGIC - The decline appears across most stores and customer groups.
# MAGIC
# MAGIC Evidence against this hypothesis:
# MAGIC
# MAGIC - Basket size remains stable for most customer segments.
# MAGIC - Declines are isolated to specific stores or events.

# COMMAND ----------

# MAGIC %md
# MAGIC ### H2: Non-Loyalty Customers Are Driving the Decline
# MAGIC
# MAGIC Non-loyalty shoppers may be spending significantly less than loyalty members, reducing overall basket value.
# MAGIC
# MAGIC Evidence supporting this hypothesis:
# MAGIC
# MAGIC - Non-loyalty basket values decline faster than loyalty basket values.
# MAGIC - The share of non-loyalty transactions increases over time.
# MAGIC
# MAGIC Evidence against this hypothesis:
# MAGIC
# MAGIC - Loyalty and non-loyalty customers show similar trends.
# MAGIC - Customer mix remains unchanged throughout the year.

# COMMAND ----------

# MAGIC %md
# MAGIC ### H3: Nearby Competitors Are Reducing Customer Spend
# MAGIC
# MAGIC The opening of nearby discount competitors may have encouraged customers to split purchases across retailers.
# MAGIC
# MAGIC Evidence supporting this hypothesis:
# MAGIC
# MAGIC - Stores with nearby competitors experience larger basket value declines.
# MAGIC - Basket decline accelerates after competitor opening dates.
# MAGIC
# MAGIC Evidence against this hypothesis:
# MAGIC
# MAGIC - Competitor stores perform similarly to non-competitor stores.
# MAGIC - No measurable change occurs after competitor openings.

# COMMAND ----------

# MAGIC %md
# MAGIC ### H4: Stockouts Are Reducing Basket Value
# MAGIC
# MAGIC Product unavailability may prevent customers from completing intended purchases, reducing transaction value.
# MAGIC
# MAGIC Evidence supporting this hypothesis:
# MAGIC
# MAGIC - Basket values are lower on stockout days.
# MAGIC - Stores with frequent stockouts experience larger declines.
# MAGIC
# MAGIC Evidence against this hypothesis:
# MAGIC
# MAGIC - Basket values are unchanged during stockout events.
# MAGIC - Stockout frequency is unrelated to basket performance.

# COMMAND ----------

# MAGIC %md
# MAGIC ### H5: Store Format Influences Basket Performance
# MAGIC
# MAGIC Customer spending patterns may differ across Large, Medium, and Express stores.
# MAGIC
# MAGIC Evidence supporting this hypothesis:
# MAGIC
# MAGIC - Certain store formats experience greater basket-value declines.
# MAGIC - Basket-size trends differ significantly across formats.
# MAGIC
# MAGIC Evidence against this hypothesis:
# MAGIC
# MAGIC - All store formats demonstrate similar behaviour.

# COMMAND ----------

# MAGIC %md
# MAGIC # Data Preparation and Quality Assessment

# COMMAND ----------

## Dataset Dimensions

pd.DataFrame({
    'Dataset': ['Transactions', 'Stores', 'Stockouts'],
    'Rows': [
        transactions.shape[0],
        stores.shape[0],
        stockouts.shape[0]
    ],
    'Columns': [
        transactions.shape[1],
        stores.shape[1],
        stockouts.shape[1]
    ]
})

# COMMAND ----------

## Data Coverage

print("Transaction Date Range")

print(
    f"Start Date: {transactions['transaction_date'].min()}"
)

print(
    f"End Date: {transactions['transaction_date'].max()}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Missing Values Analysis

# COMMAND ----------

## Transactions
transactions.isnull().sum().sort_values(
    ascending=False
)

## Stores
stores.isnull().sum().sort_values(
    ascending=False
)

## Stockouts
stockouts.isnull().sum().sort_values(
    ascending=False
)


# COMMAND ----------

# MAGIC %md
# MAGIC # Analyse and Segment

# COMMAND ----------

# MAGIC %md
# MAGIC ## H1: Customer Spending Behaviour Has Changed

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hypothesis 1
# MAGIC
# MAGIC Customers may be spending less per visit due to changing shopping behaviour.
# MAGIC
# MAGIC If this hypothesis is true, we should observe:
# MAGIC
# MAGIC - Declining average basket value over time.
# MAGIC - Declining average item count over time.
# MAGIC - Growth in smaller baskets and fewer large baskets.

# COMMAND ----------

##Creating a monthly summary table. To show if customer's shipping habits change from one month to the next

monthly_trends = (
    transactions
    .groupby('month')
    .agg(
        avg_basket_value=('basket_value_zar', 'mean'),
        avg_items=('num_items', 'mean')
    )
    .reset_index()
)

monthly_trends

# COMMAND ----------

# MAGIC %md
# MAGIC ##Visual 1: Average Basket Value

# COMMAND ----------

plt.figure(figsize=(12,6))

sns.lineplot(
    data=monthly_trends,
    x=monthly_trends['month'].astype(str),
    y='avg_basket_value',
    marker='o',
    linewidth=3
)

plt.title(
    'Average Basket Value Trend',
    fontsize=16,
    fontweight='bold'
)

plt.ylabel('Average Basket Value (ZAR)')
plt.xlabel('Month')

plt.xticks(rotation=45)

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##Visual 2: Average Items Per Basket 
# MAGIC

# COMMAND ----------

plt.figure(figsize=(12,6))

sns.lineplot(
    data=monthly_trends,
    x=monthly_trends['month'].astype(str),
    y='avg_items',
    marker='o',
    linewidth=3,
    color='red'
)

plt.title(
    'Average Items Per Basket Trend',
    fontsize=16,
    fontweight='bold'
)

plt.ylabel('Average Items')
plt.xlabel('Month')

plt.xticks(rotation=45)

plt.show()

# COMMAND ----------

##Creating Basket Categories

transactions['basket_band'] = pd.cut(
    transactions['basket_value_zar'],
    bins=[0,100,300,600,float('inf')],
    labels=[
        'Small',
        'Medium',
        'Large',
        'Very Large'
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Comparing H1 vs H2

# COMMAND ----------

half_year = np.where(
    transactions['month'].dt.month <= 6,
    'H1 2025',
    'H2 2025'
)

basket_mix = pd.crosstab(
    transactions['basket_band'],
    half_year,
    normalize='columns'
) * 100

basket_mix.round(2)

# COMMAND ----------

##Compare H1 vs H2

basket_mix = pd.crosstab(
    transactions['basket_band'],
    half_year,
    normalize='columns'
) * 100

basket_mix.round(2)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Visual 3

# COMMAND ----------

basket_mix.plot(
    kind='bar',
    figsize=(10,6)
)

plt.title(
    'Basket Mix Distribution: H1 vs H2'
)

plt.ylabel('% of Transactions')

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Basket Composition Shift
# MAGIC
# MAGIC The second half of the year contains a higher proportion of Small and Medium baskets and fewer Large and Very Large baskets.
# MAGIC
# MAGIC This indicates that the basket-size decline is not being driven by a few extreme transactions.
# MAGIC
# MAGIC Instead, customer purchasing behaviour appears to be shifting toward smaller shopping trips.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hypothesis 1 Conclusion
# MAGIC
# MAGIC Status: Supported
# MAGIC
# MAGIC Evidence suggests that customer purchasing behaviour changed during 2025.
# MAGIC
# MAGIC Key observations:
# MAGIC
# MAGIC - Average basket value declined.
# MAGIC - Average item count declined.
# MAGIC - Small baskets became more common.
# MAGIC - Large baskets became less common.
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC # H2: Loyalty Impact
# MAGIC

# COMMAND ----------

## Compare Customer Groups

loyalty_summary = transactions.groupby(
    'is_loyalty_member'           ##Seperate loyalty customers and non-loyalty customers
)['basket_value_zar'].mean()      ##Calculate average spending

display(loyalty_summary.astype(float).round(2)) ##Round off to 2 decimal places

# COMMAND ----------

## Compare spending between H1 and H2

loyalty_comparison = transactions.assign(
    half_year=np.where(
        transactions['month'].dt.month <= 6,
        'H1 2025',
        'H2 2025'
    )
).groupby(
    ['half_year', 'is_loyalty_member']
)['basket_value_zar'].mean()

display(loyalty_comparison.astype(float).round(2))

# COMMAND ----------

loyalty_comparison.unstack().plot(
    kind='bar',
    figsize=(9, 5),
    color=['orange', 'steelblue']
)

plt.title('Average Basket Value by Loyalty Status')
plt.xlabel('Half Year')
plt.ylabel('Average Basket Value (R)')
plt.xticks(rotation=0)
plt.legend(title='Loyalty Member')

plt.show()

# COMMAND ----------

##Check customer transaction mix

loyalty_mix = pd.crosstab(
    transactions.assign(
        half_year=np.where(
            transactions['month'].dt.month <= 6,
            'H1 2025',
            'H2 2025'
        )
    )['half_year'],
    transactions['is_loyalty_member'],
    normalize='index'
) * 100

display(loyalty_mix.round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## H2: Loyalty Analysis Findings
# MAGIC
# MAGIC The analysis compares average basket values between loyalty
# MAGIC and non-loyalty customers.
# MAGIC
# MAGIC ### Observations
# MAGIC
# MAGIC - Both groups experienced declining average basket values.
# MAGIC - Loyalty customers maintained higher average basket values.
# MAGIC - Non-loyalty customers experienced a larger decline.
# MAGIC
# MAGIC ### Conclusion
# MAGIC
# MAGIC The findings suggest that loyalty membership is associated
# MAGIC with higher spending per transaction.
# MAGIC
# MAGIC But, we need to do more investigations so that we can understand the differences

# COMMAND ----------

# MAGIC %md
# MAGIC # H3: Competitor Impact Analysis
# MAGIC
# MAGIC ## Business Hypothesis
# MAGIC
# MAGIC The opening of nearby competitors may be contributing
# MAGIC to declining basket values at FreshMart stores.
# MAGIC
# MAGIC ### Objective
# MAGIC
# MAGIC Compare the spending patterns of stores with nearby
# MAGIC competitors against stores without competitors.
# MAGIC
# MAGIC ### Key Metric
# MAGIC
# MAGIC Average Basket Value (ZAR)
# MAGIC

# COMMAND ----------

## Combine Transactions and Stores

freshmart = transactions.merge(
    stores,
    on='store_id',
    how='left'
)

display(freshmart.head())

# COMMAND ----------

## Compare average basket values
## Calculate the average spending for stores with and without competitors

competitor_summary = freshmart.groupby(
    'has_nearby_competitor'
)['basket_value_zar'].mean()

display(competitor_summary.astype(float).round(2))


# COMMAND ----------

## Investigate if competitor stores experienced a greater decline

competitor_comparison = freshmart.assign(
    half_year=np.where(
        freshmart['month'].dt.month <= 6,
        'H1 2025',
        'H2 2025'
    )
).groupby(
    ['half_year', 'has_nearby_competitor']
)['basket_value_zar'].mean()

display(competitor_comparison.astype(float).round(2))

# COMMAND ----------

competitor_comparison.unstack().plot(
    kind='bar',
    figsize=(9, 5),
    color=['steelblue', 'orange']
)

plt.title('Average Basket Value by Competitor Presence')
plt.xlabel('Half Year')
plt.ylabel('Average Basket Value (R)')

plt.xticks(rotation=0)
plt.legend(title='Nearby Competitor')

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## H3: Competitor Impact Findings
# MAGIC
# MAGIC ### Findings
# MAGIC
# MAGIC The analysis revealed that stores with nearby competitors
# MAGIC experienced a greater decline in average basket value
# MAGIC during 2025.
# MAGIC
# MAGIC - Stores with competitors: 15.8% decline
# MAGIC - Stores without competitors: 7.2% decline
# MAGIC
# MAGIC ### Business Interpretation
# MAGIC
# MAGIC These findings suggest that nearby competition may be
# MAGIC associated with declining basket values.
# MAGIC
# MAGIC However, the analysis does not establish whether
# MAGIC competitor openings caused the decline.
# MAGIC
# MAGIC ### Hypothesis Status
# MAGIC
# MAGIC Partially Supported
# MAGIC
# MAGIC Further investigation would be required to establish
# MAGIC the direct impact of competitor activity.

# COMMAND ----------

# MAGIC %md
# MAGIC # H4: Stockout Impact Analysis
# MAGIC
# MAGIC ## Business Hypothesis
# MAGIC
# MAGIC Product stockouts may contribute to declining basket values
# MAGIC because customers cannot purchase all the products they need.
# MAGIC
# MAGIC ### Objective
# MAGIC
# MAGIC Compare average basket values on days with recorded stockouts
# MAGIC against days without recorded stockouts.
# MAGIC
# MAGIC ### Key Metric
# MAGIC
# MAGIC Average Basket Value (ZAR)

# COMMAND ----------

## Examine the stockout dataset
display(stockouts.head())

print("Total Stockout Events:", len(stockouts))

##Total Stockout Events: 119





# COMMAND ----------

## Identify transactions on stockout days
## Make sure both date columns have the correct format

transactions['transaction_date'] = pd.to_datetime(
    transactions['transaction_date']
)

stockouts['date'] = pd.to_datetime(
    stockouts['date']
)

## Create a list of store dates where stockouts occurred
stockout_days = stockouts[
    ['store_id', 'date']
].drop_duplicates()

## Combine the datasets
stockout_analysis = transactions.merge(
    stockout_days,
    left_on=['store_id', 'transaction_date'],
    right_on=['store_id', 'date'],
    how='left'
)


# COMMAND ----------

## Create stockout categories
## Labeling transactions

stockout_analysis['stockout_status'] = np.where(
    stockout_analysis['date'].notna(),
    'Stockout Day',
    'No Stockout'
)

## If the stockout date exists, label it Stockout Day.
## Otherwise, label it No Stockout.

# COMMAND ----------

## Compare average basket values

start_date = stockouts['date'].min()
end_date = stockouts['date'].max()

stockout_period = stockout_analysis[
    stockout_analysis['transaction_date'].between(
        start_date, end_date
    )
]

## Calculate average basket values

stockout_summary = stockout_period.groupby(
    'stockout_status'
)['basket_value_zar'].mean()

display(stockout_summary.astype(float).round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## H4: Stockout Impact Findings
# MAGIC
# MAGIC ### Findings
# MAGIC
# MAGIC - Average basket value on stockout days was R232.24.
# MAGIC - Average basket value on non-stockout days was R256.77.
# MAGIC - Customers spent R24.53 less per transaction on stockout days.
# MAGIC
# MAGIC ### Business Interpretation
# MAGIC
# MAGIC Customers spent less on days when stores experienced stockouts.
# MAGIC
# MAGIC This suggests that unavailable products may be contributing to smaller basket values.
# MAGIC
# MAGIC However, other factors could also explain the difference.
# MAGIC
# MAGIC ### Hypothesis Status
# MAGIC
# MAGIC Partially Supported

# COMMAND ----------

# MAGIC %md
# MAGIC # H5: Store Format Impact Analysis
# MAGIC
# MAGIC ## Business Hypothesis
# MAGIC
# MAGIC Different store formats may experience different
# MAGIC changes in average basket value.
# MAGIC
# MAGIC ### Objective
# MAGIC
# MAGIC Compare average basket values across Large,
# MAGIC Medium and Express stores.
# MAGIC
# MAGIC ### Key Metric
# MAGIC
# MAGIC Average Basket Value (ZAR)

# COMMAND ----------

##Compare store formats

store_summary = freshmart.groupby(  ##Seperates transactions by store fromat
    'store_format'
)['basket_value_zar'].mean()         ##Calculate avg basket value

display(store_summary.astype(float).round(2))


# COMMAND ----------

## Investigate which store format experienced the greatest decline

store_comparison = freshmart.assign(
    half_year=np.where(
        freshmart['month'].dt.month <= 6,
        'H1 2025',
        'H2 2025'
    )
).groupby(
    ['half_year', 'store_format']
)['basket_value_zar'].mean()

display(store_comparison.astype(float).round(2))

# COMMAND ----------

store_comparison.unstack().plot(
    kind='bar',
    figsize=(9, 5)
)

plt.title('Average Basket Value by Store Format')
plt.xlabel('Half Year')
plt.ylabel('Average Basket Value (R)')

plt.xticks(rotation=0)
plt.legend(title='Store Format')

plt.tight_layout()
plt.show()


# COMMAND ----------

## Calculate how much average spending fell for each store format

store_change = store_comparison.unstack().T

store_change['percentage_change'] = (
    (store_change['H2 2025'] - store_change['H1 2025'])
    / store_change['H1 2025']
) * 100

display(store_change.astype(float).round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## H5: Store Format Impact Findings
# MAGIC
# MAGIC ### Findings
# MAGIC
# MAGIC All three store formats experienced declining
# MAGIC average basket values during 2025.
# MAGIC
# MAGIC - Large stores: 11.19% decline
# MAGIC - Medium stores: 9.02% decline
# MAGIC - Express stores: 8.11% decline
# MAGIC
# MAGIC ### Business Interpretation
# MAGIC
# MAGIC Large stores experienced the biggest decline
# MAGIC in average basket value.
# MAGIC
# MAGIC This suggests that store format may be linked
# MAGIC to differences in customer spending.
# MAGIC
# MAGIC However, other factors could also explain
# MAGIC these differences.
# MAGIC
# MAGIC ### Hypothesis Status
# MAGIC
# MAGIC Partially Supported

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 5: Root Cause Analysis
# MAGIC
# MAGIC ## Objective
# MAGIC
# MAGIC To identify the possible reasons why FreshMart customers
# MAGIC are spending less per transaction.
# MAGIC
# MAGIC ## Key Findings
# MAGIC
# MAGIC Our analysis identified the following:
# MAGIC
# MAGIC 1. **Customer Behaviour:** Customers are buying fewer items
# MAGIC    and spending less per transaction.
# MAGIC
# MAGIC 2. **Loyalty:** Non-loyalty customers experienced a larger
# MAGIC    decline in basket value than loyalty members.
# MAGIC
# MAGIC 3. **Competition:** Stores with nearby competitors experienced
# MAGIC    greater declines in basket value.
# MAGIC
# MAGIC 4. **Stockouts:** Average basket values were lower on days
# MAGIC    when products were out of stock.
# MAGIC
# MAGIC 5. **Store Format:** Large stores experienced the biggest
# MAGIC    decline in average basket value.
# MAGIC
# MAGIC ## Business Interpretation
# MAGIC
# MAGIC FreshMart's declining basket value may be linked to
# MAGIC changing shopping habits, competition, and stockouts.
# MAGIC
# MAGIC These factors could be contributing to customers
# MAGIC spending less per visit.
# MAGIC
# MAGIC However, further investigation is needed to confirm
# MAGIC the exact causes.
# MAGIC
# MAGIC ## Conclusion
# MAGIC
# MAGIC FreshMart should focus on improving product availability,
# MAGIC encouraging loyalty membership, and reviewing competition
# MAGIC at affected stores.
# MAGIC
# MAGIC These actions could help improve average basket values.

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 6: Business Recommendations
# MAGIC
# MAGIC ## Objective
# MAGIC
# MAGIC To recommend actions that FreshMart can take to improve
# MAGIC customer spending and increase average basket value.
# MAGIC
# MAGIC ## Recommendations
# MAGIC
# MAGIC ### 1. Improve Product Availability
# MAGIC
# MAGIC **Finding:** Basket values were lower on stockout days.
# MAGIC
# MAGIC **Recommendation:** Improve stock monitoring and
# MAGIC replenishment to reduce product shortages.
# MAGIC
# MAGIC **Expected Outcome:** Customers may be able to purchase
# MAGIC more of the items they need.
# MAGIC
# MAGIC ### 2. Encourage Loyalty Membership
# MAGIC
# MAGIC **Finding:** Non-loyalty customers experienced a larger
# MAGIC decline in basket value.
# MAGIC
# MAGIC **Recommendation:** Encourage customers to join the
# MAGIC loyalty programme through targeted promotions and rewards.
# MAGIC
# MAGIC **Expected Outcome:** Increased loyalty participation
# MAGIC and potentially higher customer spending.
# MAGIC
# MAGIC ### 3. Respond to Competition
# MAGIC
# MAGIC **Finding:** Stores with nearby competitors experienced
# MAGIC greater declines in basket value.
# MAGIC
# MAGIC **Recommendation:** Review pricing and promotions at
# MAGIC stores facing competition.
# MAGIC
# MAGIC **Expected Outcome:** Improved competitiveness and
# MAGIC potentially higher basket values.
# MAGIC
# MAGIC ### 4. Focus on Large Stores
# MAGIC
# MAGIC **Finding:** Large stores experienced the greatest
# MAGIC decline in average basket value.
# MAGIC
# MAGIC **Recommendation:** Investigate Large stores and
# MAGIC introduce targeted promotions where appropriate.
# MAGIC
# MAGIC **Expected Outcome:** Improved basket performance
# MAGIC at affected stores.
# MAGIC
# MAGIC ## Measuring Success
# MAGIC
# MAGIC FreshMart should monitor:
# MAGIC
# MAGIC - Average Basket Value (ZAR)
# MAGIC - Average Items per Transaction
# MAGIC - Loyalty Membership Participation
# MAGIC - Number of Stockout Events
# MAGIC - Basket Value by Store Format
# MAGIC
# MAGIC ## Conclusion
# MAGIC
# MAGIC FreshMart should prioritise improving product
# MAGIC availability, encouraging loyalty participation,
# MAGIC and responding to nearby competition.
# MAGIC
# MAGIC These recommendations should be tested and
# MAGIC monitored to determine whether they improve
# MAGIC average basket values.

# COMMAND ----------

# DBTITLE 1,FreshMart 2025: Basket Value in Steady Decline
# MAGIC %md
# MAGIC # FreshMart 2025: Basket Value in Steady Decline
# MAGIC
# MAGIC ## Executive Summary
# MAGIC
# MAGIC FreshMart's 42 stores rang up R17.7 million across 64,330 transactions in 2025, and customer traffic held steady all year. The problem is what customers put in their baskets: average basket value fell 17.1%, from R299.82 in January to R248.56 in December, dropping in every month except a small uptick in May. Shoppers also took fewer items home, with the average basket shrinking from 14.75 to 12.06 items (−18.2%). Monthly revenue ended the year 9.1% below January, peaking at R1.55 million in May and bottoming at R1.40 million in September. The evidence points to customers buying less per visit rather than visiting less often, and five candidate causes are queued for testing. :citation[notebook_cell.b95b6fd2-173f-40ef-9ebe-eb807ceba474] :citation[notebook_cell.dc400aa6-37f2-4975-93d4-1ef77abd72bf]
# MAGIC
# MAGIC ## 2025 Monthly Performance
# MAGIC
# MAGIC Transaction volumes stayed within a narrow band of 4,840 to 5,829 per month, confirming that foot traffic is not the issue. Revenue, average basket value, and basket size, however, all trended downward over the year. :citation[notebook_cell.1a56c5c3-078e-40ae-902a-705f2be767ee]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/fd6dc3c2-5e10-4e06-b6d7-8d9aed57f241/result/0
# MAGIC :::
# MAGIC
# MAGIC The clearest signal is the near-unbroken slide in average basket value, from R299.82 in January to R248.56 in December:
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/fd6dc3c2-5e10-4e06-b6d7-8d9aed57f241/visualization/d2b2ba43-d7b1-4c3b-bb73-b95f5a67b8ca
# MAGIC :::
# MAGIC
# MAGIC The fall in spend per basket is mirrored almost exactly by the number of items in each basket. Customers are not making fewer trips — they are leaving the store with less each time. :citation[notebook_cell.dc400aa6-37f2-4975-93d4-1ef77abd72bf]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/fd6dc3c2-5e10-4e06-b6d7-8d9aed57f241/visualization/ddb28335-6b98-4fd2-acac-028e541d97df
# MAGIC :::
# MAGIC
# MAGIC ## What the Trend Suggests
# MAGIC
# MAGIC The working hypothesis is that customer spending behaviour has changed: under economic pressure or shifting shopping habits, customers are trimming items from every basket, a pattern that appears across most stores and customer groups. :citation[notebook_cell.358bc84f-882b-46b0-93f6-89bd34c0975d]
# MAGIC
# MAGIC ## Candidate Causes to Test Next
# MAGIC
# MAGIC Four further hypotheses are framed for the next phase of analysis. Each is described in the notebook with the evidence that would confirm or rule it out, but none has been tested against the data yet:
# MAGIC
# MAGIC * **Non-loyalty customers are driving the decline** — would be confirmed if non-loyalty baskets shrink faster than loyalty baskets, or if their share of transactions grows over time. :citation[notebook_cell.cc4f2a16-5f7c-4bfb-8223-ac62b36cc926]
# MAGIC * **Nearby competitors are reducing spend** — would be confirmed if stores near newly opened discount competitors show steeper basket declines, especially after the competitor opening dates recorded in the store data. :citation[notebook_cell.df5e6a8d-10cf-4da8-9a3c-647c01fb711a]
# MAGIC * **Stockouts are reducing basket value** — would be confirmed if basket values are lower on stockout days or in the stores affected by the 119 recorded stockout events. :citation[notebook_cell.fc56e8b4-b084-4cb3-96fb-e87b06f69354]
# MAGIC * **Store format influences basket performance** — would be confirmed if Large, Medium, and Express stores show significantly different basket-size trends. :citation[notebook_cell.8c5453f5-f902-406f-bf83-8a93b936de0c]
# MAGIC
# MAGIC ## Data Coverage and Quality
# MAGIC
# MAGIC The analysis draws on three linked datasets covering the full 2025 calendar year, from 1 January to 31 December 2025: :citation[notebook_cell.1a032ba7-633c-4b20-a3dd-b92f80c4c24b]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/6ee0d229-2ab4-4010-9166-b597823d8152/result/0
# MAGIC :::
# MAGIC
# MAGIC The stores and stockouts datasets are complete, with no missing values. The transactions dataset, however, is missing a customer ID for 35,674 of 64,330 transactions (55.5%), so any customer-level or loyalty analysis can only cover identified shoppers and should be caveated accordingly. :citation[notebook_cell.ab5b63e2-904b-4c41-b9d9-3c8c0c6f9326] :citation[notebook_cell.dd2a2463-9890-4d26-a105-a9d78753d09b]
# MAGIC
# MAGIC ## Conclusion
# MAGIC
# MAGIC FreshMart's 2025 revenue softness is a basket problem, not a traffic problem. Customers kept coming at the same rate all year but left with 17.1% less value per basket, pulling monthly revenue 9.1% lower by December. The immediate priority is to test the loyalty, competitor, stockout, and store-format hypotheses against the transaction, store, and stockout data to identify which levers can arrest the decline.
