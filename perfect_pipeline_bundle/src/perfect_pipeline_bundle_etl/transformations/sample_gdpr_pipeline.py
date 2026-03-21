from pyspark import pipelines as dp
from pyspark.sql.functions import col, count, countDistinct, when

catalog = "workspace"
schema = "default"

# ----------------------------
# Bronze Layer - Raw Data Ingestion
# ----------------------------

@dp.table(
   name=f"{catalog}.{schema}.users_bronze",
   comment='Raw users data loaded from source'
)
def users_bronze():
   return (
     spark.readStream.table(f"{catalog}.{schema}.source_users")
   )

@dp.table(
   name=f"{catalog}.{schema}.clicks_bronze",
   comment='Raw clicks data loaded from source'
)
def clicks_bronze():
   return (
       spark.readStream.table(f"{catalog}.{schema}.source_clicks")
   )

# ----------------------------
# Silver Layer - Data Cleaning and Enrichment
# ----------------------------

@dp.temporary_view()
@dp.expect_or_drop('valid_email', "email IS NOT NULL")
def users_bronze_view():
    return (
        spark.readStream
            .table(f"{catalog}.{schema}.users_bronze")
            .withColumn('registration_date', col('registration_date').cast('timestamp'))
            .dropDuplicates(['user_id', 'registration_date'])
            .select('user_id', 'username', 'email', 'registration_date', 'user_preferences')
    )

dp.create_streaming_table(
   name=f"{catalog}.{schema}.users_silver",
   comment='Cleaned and standardized users data'
)

dp.create_auto_cdc_flow(
    target=f"{catalog}.{schema}.users_silver",
    source="users_bronze_view",
    keys=["user_id"],
    sequence_by="registration_date",
)

@dp.table(
   name=f"{catalog}.{schema}.clicks_silver",
   comment='Cleaned and standardized clicks data'
)
@dp.expect_or_drop('valid_click_timestamp', "click_timestamp IS NOT NULL")
def clicks_silver():
    return (
        spark.readStream
            .table(f"{catalog}.{schema}.clicks_bronze")
            .withColumn('click_timestamp', col('click_timestamp').cast('timestamp'))
            .withWatermark('click_timestamp', '10 minutes')
            .dropDuplicates(['click_id'])
            .select('click_id', 'user_id', 'url_clicked', 'click_timestamp', 'device_type', 'ip_address')
    )

@dp.table(
   name=f"{catalog}.{schema}.user_clicks_silver",
   comment='Joined users and clicks data on user_id'
)
def user_clicks_silver():
    # Read users_silver as a static DataFrame - each refresh
    # will use a snapshot of the users_silver table.
    users = spark.read.table(f"{catalog}.{schema}.users_silver")

    # Read clicks_silver as a streaming DataFrame.
    clicks = spark.readStream.table(f"{catalog}.{schema}.clicks_silver")

    # Perform the join - join of a static dataset with a
    # streaming dataset creates a streaming table.
    joined_df = clicks.join(users, on='user_id', how='inner')

    return joined_df

# ----------------------------
# Gold Layer - Aggregated and Business-Level Data
# ----------------------------

@dp.materialized_view(
   name=f"{catalog}.{schema}.user_behavior_gold",
   comment='Aggregated user behavior metrics'
)
def user_behavior_gold():
    df = spark.read.table(f"{catalog}.{schema}.user_clicks_silver")
    return (
        df.groupBy('user_id')
          .agg(
              count('click_id').alias('total_clicks'),
              countDistinct('url_clicked').alias('unique_urls')
          )
    )

@dp.materialized_view(
   name=f"{catalog}.{schema}.marketing_insights_gold",
   comment='User segments for marketing insights'
)
def marketing_insights_gold():
    df = spark.read.table(f"{catalog}.{schema}.user_behavior_gold")
    return (
        df.withColumn(
            'engagement_segment',
            when(col('total_clicks') >= 100, 'High Engagement')
            .when((col('total_clicks') >= 50) & (col('total_clicks') < 100), 'Medium Engagement')
            .otherwise('Low Engagement')
        )
    )