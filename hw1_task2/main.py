import os
import sys
import shutil
import json
from pyspark import SparkContext, SparkConf

#Настройка JAVA
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

conf = SparkConf().setAppName("ElectronicsStepByStep").setMaster("local[*]")
sc = SparkContext(conf=conf)
sc.setLogLevel("ERROR")

reviews_path = "reviews_Electronics_5.json.gz"
meta_path = "meta_Electronics.json.gz"

print("Start processing...\n")

try:
    print("=== ШАГ 1: Расчет среднего рейтинга ===")

    reviews_raw = sc.textFile(reviews_path)
    reviews_rdd = reviews_raw.map(json.loads)

    #Map: (asin, (score, 1)) -> Reduce: (asin, (sum_scores, count))
    rating_counts = reviews_rdd \
        .map(lambda x: (x['asin'], (float(x['overall']), 1))) \
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))

    #MapValues: (asin, sum/count)
    average_ratings = rating_counts.mapValues(lambda x: x[0] / x[1])

    count_step1 = average_ratings.count()
    sample_step1 = average_ratings.take(5)
    print(f"Всего уникальных товаров с рейтингом: {count_step1}")
    print("Примеры (ASIN, Средний рейтинг):")
    for row in sample_step1:
        print(f"  {row}")
    print("-" * 40 + "\n")


    print("=== ШАГ 2: Сопоставление с названиями товаров (Join) ===")

    meta_raw = sc.textFile(meta_path)

    def parse_meta(line):
        try:
            obj = eval(line)
            return (obj['asin'], obj.get('title', 'Unknown Title'))
        except:
            return None

    meta_rdd = meta_raw.map(parse_meta).filter(lambda x: x is not None)

    #Join: (asin, avg_rating) + (asin, title) -> (asin, (avg_rating, title))
    joined_data = average_ratings.join(meta_rdd)

    count_step2 = joined_data.count()
    sample_step2 = joined_data.take(5)
    print(f"Товаров после объединения (где есть и отзывы, и описание): {count_step2}")
    print("Примеры (ASIN, (Рейтинг, Название)):")
    for row in sample_step2:
        print(f"  {row}")
    print("-" * 40 + "\n")


    print("=== ШАГ 3: Фильтрация (Rating < 3) и Топ-10 худших ===")

    #x[1][0] - это рейтинг
    low_rated_products = joined_data.filter(lambda x: x[1][0] < 3.0)

    #takeOrdered сортирует по ключу (рейтингу) и берет первые N
    top_10_worst = low_rated_products.takeOrdered(10, key=lambda x: x[1][0])

    print(f"Найдено товаров с рейтингом ниже 3.0: {low_rated_products.count()}")
    print("\n>>> ТОП-10 ТОВАРОВ С НАИМЕНЬШИМ РЕЙТИНГОМ <<<")
    for i, item in enumerate(top_10_worst, 1):
        asin = item[0]
        rating = item[1][0]
        title = item[1][1]
        print(f"{i}. Rating: {rating:.2f} | Title: {title} (ID: {asin})")
    print("-" * 40 + "\n")


    print("=== ШАГ 4: Сохранение в файл ===")

    output_dir = "low_rated_electronics_output"

    #Удаляем папку, если она уже есть
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        print(f"Старая папка {output_dir} удалена.")
    
    #Сохраняем результат
    low_rated_products.saveAsTextFile(output_dir)
    print(f"Успешно сохранено в папку: {os.path.abspath(output_dir)}")

except Exception as e:
    print(f"\Ошибка!\n{e}")

finally:
    sc.stop()
