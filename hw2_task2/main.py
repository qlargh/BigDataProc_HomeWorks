import zipfile
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, radians, sin, cos, sqrt, atan2, lit, max, mean, stddev

#Инициализация Spark
spark = SparkSession.builder \
    .appName("Citibike Analysis") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

zip_filename = "JC-201902-citibike-tripdata.csv.zip"
csv_filename = "JC-201902-citibike-tripdata.csv"

if not os.path.exists(csv_filename):
    print(f"Распаковка {zip_filename}...")
    try:
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            zip_ref.extractall(".")
            extracted_files = zip_ref.namelist()
            csv_filename = [f for f in extracted_files if f.endswith('.csv')][0]
        print(f"Файл распакован: {csv_filename}")
    except FileNotFoundError:
        print(f"Ошибка: Файл {zip_filename} не найден.")
        spark.stop()
        exit()

df = spark.read.csv(csv_filename, header=True, inferSchema=True, quote='"', ignoreLeadingWhiteSpace=True)

#Фильтрация данных
if "start station id" not in df.columns:
    print("Ошибка чтения колонок. Доступные колонки:", df.columns)
else:
    #Исключаем круговые поездки и приводим типы
    df_filtered = df.filter(col("start station id") != col("end station id")) \
        .withColumn("start_lat", col("start station latitude").cast("double")) \
        .withColumn("start_lon", col("start station longitude").cast("double")) \
        .withColumn("end_lat", col("end station latitude").cast("double")) \
        .withColumn("end_lon", col("end station longitude").cast("double"))

    #Расчет дистанции (Формула Гаверсинуса)
    #Радиус Земли в метрах
    R = 6371000  

    df_rad = df_filtered \
        .withColumn("lat1", radians(col("start_lat"))) \
        .withColumn("lon1", radians(col("start_lon"))) \
        .withColumn("lat2", radians(col("end_lat"))) \
        .withColumn("lon2", radians(col("end_lon")))

    df_dist_calc = df_rad \
        .withColumn("dlat", col("lat2") - col("lat1")) \
        .withColumn("dlon", col("lon2") - col("lon1")) \
        .withColumn("a", 
            (sin(col("dlat") / 2) ** 2) + 
            (cos(col("lat1")) * cos(col("lat2")) * (sin(col("dlon") / 2) ** 2))
        ).withColumn("distance_meters", 
            lit(R) * 2 * atan2(sqrt(col("a")), sqrt(lit(1) - col("a")))
        )

    print("Вычисление статистики...")
    df_dist_calc.select("distance_meters").summary("max", "mean", "stddev", "50%").show()

spark.stop()
