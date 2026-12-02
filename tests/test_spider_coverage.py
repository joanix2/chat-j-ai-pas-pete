from app.benchmarks.sql_coverage import analyze, tier

# Schéma minimal au format tables.json de Spider : concert.stadium_id -> stadium.stadium_id
TABLE = {
    "table_names_original": ["stadium", "concert"],
    "column_names_original": [[-1, "*"], [0, "stadium_id"], [0, "name"], [0, "capacity"],
                              [1, "concert_id"], [1, "stadium_id"], [1, "year"]],
    "foreign_keys": [[5, 1]],
}


def t(sql: str) -> str | None:
    return tier(analyze(sql, TABLE))


def test_double_quoted_string_is_a_literal():
    assert t('SELECT name FROM stadium WHERE name = "Glebe Park"') == "current"


def test_fk_join_group_and_aggregate_are_current():
    assert t("SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id "
             "GROUP BY T2.name") == "current"
    assert t("SELECT avg(capacity) FROM stadium WHERE capacity > 100 AND capacity < 900") == "current"


def test_sort_limit_flat_nested():
    assert t("SELECT name FROM stadium ORDER BY capacity DESC LIMIT 1") == "sort_limit"
    assert t("SELECT name, count(*) FROM stadium GROUP BY name HAVING count(*) > 1") == "flat"
    assert t("SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id "
             "GROUP BY T1.stadium_id") == "flat"  # clé de groupe non projetée
    assert t("SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)") == "nested"
    assert t("SELECT name FROM stadium EXCEPT SELECT name FROM stadium WHERE capacity > 5") == "nested"


def test_join_outside_declared_foreign_keys():
    f = analyze("SELECT name FROM stadium AS T1 JOIN concert AS T2 ON T1.capacity = T2.year", TABLE)
    assert tier(f) == "flat" and "join_not_on_fk" in f.blockers
