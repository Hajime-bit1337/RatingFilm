"""Проверка сохранённых таблиц RatingFilm средствами стандартной библиотеки."""

import argparse
import csv
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GENRES = ("Драма", "Комедия", "Фантастика", "Детектив", "Приключения")
ALLOWED_RATINGS = frozenset(Decimal(half) / 2 for half in range(2, 11))
CSV_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_table(
    path: Path, columns: tuple[str, ...], expected_rows: int
) -> Iterator[tuple[str, list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            require(
                tuple(header) == columns,
                f"{path}: ожидаются столбцы {', '.join(columns)}",
            )
            count = 0
            for row in reader:
                location = f"{path}:{reader.line_num}"
                require(len(row) == len(columns), f"{location}: неверное число полей")
                require(all(value.strip() for value in row), f"{location}: пустое поле")
                count += 1
                yield location, row
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    require(count == expected_rows, f"{path}: строк {count}, ожидалось {expected_rows}")


def positive_id(text: str, column: str, location: str) -> int:
    require(
        text.isascii() and text.isdecimal(),
        f"{location}: {column} должен быть целым числом",
    )
    value = int(text)
    require(value > 0, f"{location}: {column} должен быть положительным")
    return value


def add_id(ids: set[int], text: str, column: str, location: str) -> int:
    value = positive_id(text, column, location)
    require(value not in ids, f"{location}: повторный {column}={value}")
    ids.add(value)
    return value


def number(text: str, column: str, location: str) -> Decimal:
    message = f"{location}: неверное число в {column}"
    require(CSV_NUMBER.fullmatch(text) is not None, message)
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(message) from error
    require(isfinite(value), f"{location}: {column} должен быть конечным числом")
    return value


def verify_parameters(
    path: Path, columns: tuple[str, ...], source_ids: set[int]
) -> None:
    ids: set[int] = set()
    for location, (raw_id, *parameters) in read_table(path, columns, len(source_ids)):
        key = add_id(ids, raw_id, columns[0], location)
        require(key in source_ids, f"{location}: неизвестный {columns[0]}={key}")
        for column, text in zip(columns[1:], parameters):
            value = number(text, column, location)
            if column == "popularity_weight":
                require(value > 0, f"{location}: {column} должен быть положительным")


def verify_data(
    data_dir: Path, profile: Mapping[str, int], *, include_private: bool = False
) -> None:
    movie_ids: set[int] = set()
    titles: set[str] = set()
    genres: Counter[str] = Counter()
    movies = data_dir / "movies.csv"
    for location, (raw_id, title, genre) in read_table(
        movies, ("movie_id", "title", "genre"), profile["movies"]
    ):
        add_id(movie_ids, raw_id, "movie_id", location)
        require(title not in titles, f"{location}: повторное название {title!r}")
        require(genre in GENRES, f"{location}: неизвестный жанр {genre!r}")
        titles.add(title)
        genres[genre] += 1
    per_genre, extra = divmod(profile["movies"], len(GENRES))
    expected_genres = {genre: per_genre + (i < extra) for i, genre in enumerate(GENRES)}
    require(
        genres == Counter(expected_genres),
        f"{movies}: нарушено распределение фильмов по жанрам",
    )

    user_ids: set[int] = set()
    for location, (raw_id,) in read_table(
        data_dir / "users.csv", ("user_id",), profile["users"]
    ):
        add_id(user_ids, raw_id, "user_id", location)

    rating_ids: set[int] = set()
    pairs: set[tuple[int, int]] = set()
    first_day = date(2025, 1, 1)
    last_day = first_day + timedelta(days=profile["days"] - 1)
    previous = (first_day, 0)
    ratings = data_dir / "ratings.csv"
    columns = ("rating_id", "user_id", "movie_id", "timestamp", "rating")
    for location, (raw_id, raw_user, raw_movie, timestamp, score) in read_table(
        ratings, columns, profile["ratings"]
    ):
        rating_id = add_id(rating_ids, raw_id, "rating_id", location)
        user_id = positive_id(raw_user, "user_id", location)
        movie_id = positive_id(raw_movie, "movie_id", location)
        require(user_id in user_ids, f"{location}: неизвестный user_id={user_id}")
        require(movie_id in movie_ids, f"{location}: неизвестный movie_id={movie_id}")
        pair = (user_id, movie_id)
        require(
            pair not in pairs, f"{location}: повторная пара пользователь–фильм {pair}"
        )
        pairs.add(pair)
        require(
            number(score, "rating", location) in ALLOWED_RATINGS,
            f"{location}: ожидается оценка 1–5 с шагом 0,5",
        )
        try:
            day = date.fromisoformat(timestamp)
        except ValueError as error:
            raise ValueError(f"{location}: неверная дата {timestamp!r}") from error
        require(
            day.isoformat() == timestamp,
            f"{location}: ожидается дата в формате YYYY-MM-DD",
        )
        require(
            first_day <= day <= last_day,
            f"{location}: дата вне диапазона {first_day} — {last_day}",
        )
        require(
            previous < (day, rating_id),
            f"{location}: нарушен порядок по timestamp и rating_id",
        )
        previous = (day, rating_id)

    if include_private:
        verify_parameters(
            data_dir / "private/movie_parameters.csv",
            ("movie_id", "base_rating", "popularity_weight"),
            movie_ids,
        )
        verify_parameters(
            data_dir / "private/user_parameters.csv",
            ("user_id", "rating_bias"),
            user_ids,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Проверить CSV с синтетическими данными RatingFilm"
    )
    parser.add_argument(
        "--profile", choices=("quick", "main", "fallback"), default="main"
    )
    parser.add_argument(
        "--data-dir", type=Path, help="Каталог с CSV (по умолчанию runs/<profile>/data)"
    )
    parser.add_argument(
        "--include-private",
        action="store_true",
        help="Также проверить таблицы параметров генерации",
    )
    args = parser.parse_args()
    data_dir = (
        args.data_dir
        if args.data_dir is not None
        else ROOT / "runs" / args.profile / "data"
    )
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        profile = config["profiles"][args.profile]
        verify_data(data_dir, profile, include_private=args.include_private)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Проверка не прошла. {error}\n")
    print(
        f"Проверка пройдена. Фильмов {profile['movies']}, пользователей {profile['users']}, "
        f"оценок {profile['ratings']}."
    )
    if args.include_private:
        print("Проверены обе таблицы параметров генерации.")


if __name__ == "__main__":
    main()
