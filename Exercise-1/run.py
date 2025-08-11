import requests
import argparse
import numpy as np
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
from typing import Tuple

API_BASE_URL = "https://wikimedia.org/api/rest_v1/metrics"
TOP_ENDPOINT = "pageviews/top"
TOP_ARGS = "{project}/{access}/{year}/{month}/{day}"


def parse_args() -> argparse.Namespace:
    """Parse start and end dates from CLI"""

    parser = argparse.ArgumentParser(description="Process start and end dates.")
    parser.add_argument("start", type=str, help="The start date in YYYYMMDD format")
    parser.add_argument("end", type=str, help="The end date in YYYYMMDD format")

    args = parser.parse_args()
    return args


def __api__(end_point: str, args: str, api_url: str = API_BASE_URL) -> dict:
    """Generic API request"""

    url = "/".join([api_url, end_point, args])
    response = requests.get(url, headers={"User-Agent": "wiki parcer"})
    if response.status_code == 200:
        return response.json()
    else:
        pass


def get_top_wiki_articles(project: str, year: str, month: str, day: str, access: str = "all-access") -> dict:
    """Fetch top articles for a given date"""
    args = TOP_ARGS.format(project=project, access=access, year=year, month=month, day=day)
    return __api__(TOP_ENDPOINT, args)


def collect_data(start_date: dt.datetime, end_date: dt.datetime) -> pd.DataFrame:
    """Collect top articles data for each date in range"""

    delta = dt.timedelta(days=1)
    df_list = []

    while start_date <= end_date:
        year = str(start_date.year)
        month = str(start_date.month)
        day = str(start_date.day)

        data = get_top_wiki_articles("en.wikipedia", year, month, day)
        data = pd.DataFrame(data["items"][0]["articles"])
        data["date"] = f"{year}{month}{day}"

        df_list.append(data)
        start_date += delta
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
    args = parse_args()
    start_date = dt.datetime.strptime(args.start, "%Y%m%d")
    end_date = dt.datetime.strptime(args.end, "%Y%m%d")

    df = collect_data(start_date, end_date)
    df = fill_missing_dates(df)
    df = forward_fill_views(df)

    df_top_articles = select_top_articles(df, top_n=20)
    mean_views, max_views, unique_articles = get_stats(df, df_top_articles)

    plot_data(df_top_articles, mean_views, max_views, unique_articles)


if __name__ == "__main__":
    main()
