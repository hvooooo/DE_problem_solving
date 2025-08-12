import time
import requests
import argparse
import numpy as np
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
from typing import Tuple
import sys
import logging

API_BASE_URL = "https://wikimedia.org/api/rest_v1/metrics"
TOP_ENDPOINT = "pageviews/top"
TOP_ARGS = "{project}/{access}/{year}/{month}/{day}"


def parse_args() -> tuple[dt.datetime, dt.datetime]:
    """Parse start and end dates from CLI"""

    parser = argparse.ArgumentParser(description="Process start and end dates.")
    parser.add_argument("start", type=str, help="The start date in YYYYMMDD format")
    parser.add_argument("end", type=str, help="The end date in YYYYMMDD format")

    args = parser.parse_args()
    return validate_and_order_dates(args.start, args.end)


def validate_and_order_dates(start_str: str, end_str: str) -> tuple[dt.datetime, dt.datetime]:
    """Validate date format and swap if start > end"""

    try:
        start_date = dt.datetime.strptime(start_str, "%Y%m%d")
        end_date = dt.datetime.strptime(end_str, "%Y%m%d")
    except ValueError:
        logging.error("Dates must be in YYYYMMDD format, e.g. 20230101")
        sys.exit(1)

    if start_date > end_date:
        logging.warning("Start date is after end date, swapping them.")
        start_date, end_date = end_date, start_date
    return start_date, end_date


def __api__(end_point: str, args: str, api_url: str = API_BASE_URL, max_retries: int = 5) -> dict | None:
    """Generic API request"""

    url = "/".join([api_url, end_point, args])

    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers={"User-Agent": "wiki parcer"})
            if response.status_code == 200:
                return response.json()
            else:
                logging.warning(f"API request failed with status {response.status_code} for URL: {url}")

        except requests.RequestException as e:
            logging.error(f"Request failed on attempt {attempt + 1}: {e}")

        time.sleep(2 ** attempt)

    logging.error(f"Failed to get data from API after {max_retries} attempts.")
    return None


def get_top_wiki_articles(project: str, date: dt.datetime, access: str = "all-access") -> dict:
    """Fetch top articles for a given date"""
    args = TOP_ARGS.format(
        project=project,
        access=access,
        year=date.strftime("%Y"),
        month=date.strftime("%m"),
        day=date.strftime("%d")
    )
    return __api__(TOP_ENDPOINT, args)


def collect_data(start_date: dt.datetime, end_date: dt.datetime) -> pd.DataFrame:
    """Collect top articles data for each date in range"""

    delta = dt.timedelta(days=1)
    df_list = []
    current_date = start_date

    while current_date <= end_date:
        data = get_top_wiki_articles(project="en.wikipedia", date=current_date)
        if data and "items" in data and data["items"]:
            articles = pd.DataFrame(data["items"][0]["articles"])
            articles["date"] = current_date
            df_list.append(articles)

        else:
            logging.warning(f"No data for date {current_date.strftime('%Y-%m-%d')}")

        current_date += delta

    if not df_list:
        logging.error("No data collected for the given date range")
        sys.exit(1)

    return pd.concat(df_list, ignore_index=True)


def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing dates for each article"""

    df["date"] = pd.to_datetime(df["date"])
    idx = pd.MultiIndex.from_product(
        [df["article"].unique(), pd.date_range(start=df["date"].min(), end=df["date"].max())],
        names=["article", "date"])

    df.set_index(["article", "date"], inplace=True)
    df = df.reindex(idx)
    df = df.reset_index(drop=False)

    return df


def forward_fill_views(df: pd.DataFrame) -> pd.DataFrame:
    """Forward fill missing views values per article"""
    df["views"] = df.groupby("article")["views"].transform(lambda x: x.ffill())
    return df


def select_top_articles(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Select top_n articles by last available views"""

    last_values = df.groupby("article")["views"].last()
    top_articles = last_values.nlargest(top_n)
    return df[df["article"].isin(top_articles.index)]


def calculate_mean_views(df_top_articles: pd.DataFrame) -> int:
    """Calculate mean views per article."""

    views_sum = {article: 0 for article in df_top_articles["article"].unique()}
    count = {article: 0 for article in df_top_articles["article"].unique()}

    for i in range(len(df_top_articles)):
        article = df_top_articles.iloc[i]["article"]
        views = df_top_articles.iloc[i]["views"]
        views_sum[article] += views
        count[article] += 1

    mean_views = {article: views_sum[article] / count[article] for article in views_sum}
    return int(np.nanmean(list(mean_views.values())))


def get_stats(df: pd.DataFrame, df_top_articles: pd.DataFrame) -> Tuple[int, int, int]:
    """Get key statistics for the dataset"""
    mean_views = calculate_mean_views(df_top_articles)
    max_views = df["views"].max()
    unique_articles = df["article"].nunique()
    return mean_views, max_views, unique_articles


def plot_data(df_top_articles: pd.DataFrame, mean_views: int, max_views: int, unique_articles: int) -> None:
    """Plot popularity trends for top articles"""

    title = f"Top articles wiki views (Mean: {mean_views:.2f}, Max: {max_views}, Articles: {unique_articles})"

    plt.figure(figsize=(12, 8))
    for article in df_top_articles["article"].unique():
        df_article = df_top_articles[df_top_articles["article"] == article]
        plt.plot(df_article["date"], df_article["views"], label=article)

    plt.yscale("log")
    plt.title(title)
    plt.legend()
    plt.savefig("top_articles.png")


def main():
    start_date, end_date = parse_args()

    df = collect_data(start_date, end_date)
    df = fill_missing_dates(df)
    df = forward_fill_views(df)

    df_top_articles = select_top_articles(df, top_n=20)
    mean_views, max_views, unique_articles = get_stats(df, df_top_articles)

    plot_data(df_top_articles, mean_views, max_views, unique_articles)


if __name__ == "__main__":
    main()
