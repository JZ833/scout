import pytest

from app.claims import parse_citations, split_claims


def texts(report):
    return [c.text for c in split_claims(report)]


def test_parse_citations_forms_and_repeats():
    assert parse_citations("A [2] and [1, 3] and [2].") == [2, 1, 3]
    assert parse_citations("Nothing here, not even [a] or (1).") == []


def test_each_sentence_is_a_claim_with_its_own_citations():
    claims = split_claims("Cats sleep a lot [1]. Dogs bark [2][3].")
    assert [c.citations for c in claims] == [[1], [2, 3]]


def test_citation_after_the_full_stop_stays_with_its_sentence():
    claims = split_claims("Cats sleep a lot. [1] Dogs bark. [2]")
    assert [c.citations for c in claims] == [[1], [2]]


@pytest.mark.parametrize("first", ['It is "fully operational." [1]', "It is “fully operational.” [1] [2]",
                                   "It works (mostly.) [1]", "**It works.** [1]"])
def test_a_quote_or_bracket_after_the_full_stop_still_ends_the_sentence(first):
    claims = split_claims(f"{first} Dogs bark [3].")
    assert len(claims) == 2
    assert claims[0].citations[0] == 1 and claims[1].citations == [3]


def test_a_quote_or_bracket_inside_a_sentence_does_not_end_it():
    assert len(texts("The maker (Acme Inc.) [1][2] charges 5 dollars [3].")) == 1
    assert len(texts('He asked "is it fast?" [1], and it was [2].')) == 1


def test_headings_leadins_and_gaps_are_not_claims():
    report = "# Title\n\nThere are two stages:\n\nThe sources don't cover the price.\nThe sources do not cover cost."
    assert split_claims(report) == []


def test_bullets_are_claims_without_their_markers():
    assert texts("- First point [1].\n2. Second point [2].") == ["First point [1].", "Second point [2]."]


def test_abbreviations_and_decimals_do_not_split_sentences():
    assert len(texts("Some tools, e.g. Chroma, store vectors [1].")) == 1
    assert len(texts("It took 3.5 seconds [1].")) == 1


def test_uncited_sentence_is_kept_so_it_can_be_flagged():
    assert split_claims("This has no source.")[0].citations == []


@pytest.mark.parametrize("gap", [
    "The sources do not mention what Harvey charges.",
    "The source doesn't explicitly state a price.",
    "The sources do not identify the tool that was used.",
    "The sources do not name a company.",
    "The sources do not specify the exact speed (e.g., per second) at which these copies were generated.",
])
def test_other_wordings_of_a_gap_are_not_claims(gap):
    assert split_claims(gap) == []


@pytest.mark.parametrize("claim", [
    "The source does not state how fast they were made, only that the count reached 183.",
    "The sources do not only cover pricing.",
    "The sources do not include Harvey in the free plan [2].",
])
def test_a_fact_worded_like_a_gap_is_still_checked(claim):
    assert texts(claim) == [claim]


def test_a_claim_hidden_behind_a_gap_is_still_checked():
    report = "The sources don't cover pricing, but RAG was invented in 1990 by NASA."
    assert [c.citations for c in split_claims(report)] == [[]]


def test_citation_ranges():
    assert parse_citations("A [1-3], B [5, 7–8].") == [1, 2, 3, 5, 7, 8]


def test_names_and_countries_do_not_split_sentences():
    assert len(texts("According to Smith et al. (2024), the U.S. market grew [1].")) == 1


def test_a_bare_source_list_is_not_a_claim():
    assert split_claims("Sources: [1], [2]") == []


@pytest.mark.parametrize("heading", [
    "**Performance During Tests**", "**Key Differences:**", "  __Route 1 (Fast)__  "])
def test_bold_headings_are_not_claims(heading):
    assert [c.text for c in split_claims(f"{heading}\nCats sleep [1].")] == ["Cats sleep [1]."]


@pytest.mark.parametrize("claim", [
    "**Cats sleep 15 hours a day.**",
    "**Cats sleep 15 hours [1]**",
    "**Cats** sleep 15 hours a day",
    "**Cats sleep more than any other pet that people keep at home**",
    "- **Paris**",
    "**Cats** and **dogs**"])
def test_bold_claims_are_still_checked(claim):
    assert len(split_claims(claim)) == 1
