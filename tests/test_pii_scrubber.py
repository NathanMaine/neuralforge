"""Comprehensive tests for forge.ingest.pii_scrubber — 25+ tests."""

import time
import tracemalloc

import pytest


from forge.ingest.pii_scrubber import scrub_pii, PII_PATTERNS


# ---------------------------------------------------------------------------
# scrub_pii
# ---------------------------------------------------------------------------


class TestScrubPii:
    """Tests for scrub_pii."""

    # -- SSN --

    def test_scrub_ssn(self):
        """SSN pattern is redacted."""
        text = "My SSN is 123-45-6789."
        scrubbed, counts = scrub_pii(text)
        assert "123-45-6789" not in scrubbed
        assert "[REDACTED]" in scrubbed
        assert counts["ssn"] == 1

    def test_scrub_multiple_ssns(self):
        """Multiple SSNs are all redacted."""
        text = "SSN 123-45-6789 and 987-65-4321"
        scrubbed, counts = scrub_pii(text)
        assert "123-45-6789" not in scrubbed
        assert "987-65-4321" not in scrubbed
        assert counts["ssn"] == 2

    # -- Email --

    def test_scrub_email(self):
        """Email address is redacted."""
        text = "Contact me at alice@example.com for details."
        scrubbed, counts = scrub_pii(text)
        assert "alice@example.com" not in scrubbed
        assert counts["email"] == 1

    def test_scrub_email_with_plus(self):
        """Email with + addressing is redacted."""
        text = "Email: user+tag@domain.org"
        scrubbed, counts = scrub_pii(text)
        assert "user+tag@domain.org" not in scrubbed
        assert counts["email"] == 1

    def test_scrub_email_with_dots(self):
        """Email with dots in local part is redacted."""
        text = "Send to first.last@company.co.uk"
        scrubbed, counts = scrub_pii(text)
        assert "first.last@company.co.uk" not in scrubbed

    # -- Phone --

    def test_scrub_phone_dashes(self):
        """Phone number with dashes is redacted."""
        text = "Call 555-123-4567"
        scrubbed, counts = scrub_pii(text)
        assert "555-123-4567" not in scrubbed
        assert counts["phone"] == 1

    def test_scrub_phone_dots(self):
        """Phone number with dots is redacted."""
        text = "Phone: 555.123.4567"
        scrubbed, counts = scrub_pii(text)
        assert "555.123.4567" not in scrubbed

    def test_scrub_phone_parens(self):
        """Phone with parentheses is redacted."""
        text = "Call (555) 123-4567"
        scrubbed, counts = scrub_pii(text)
        assert "(555) 123-4567" not in scrubbed

    def test_scrub_phone_with_country_code(self):
        """Phone with +1 country code is redacted."""
        text = "Reach me at +1-555-123-4567"
        scrubbed, counts = scrub_pii(text)
        assert "555-123-4567" not in scrubbed

    # -- Credit Card --

    def test_scrub_credit_card_spaces(self):
        """Credit card with spaces is redacted."""
        text = "Card: 4111 1111 1111 1111"
        scrubbed, counts = scrub_pii(text)
        assert "4111 1111 1111 1111" not in scrubbed
        assert counts["credit_card"] == 1

    def test_scrub_credit_card_dashes(self):
        """Credit card with dashes is redacted."""
        text = "Card: 4111-1111-1111-1111"
        scrubbed, counts = scrub_pii(text)
        assert "4111-1111-1111-1111" not in scrubbed
        assert counts["credit_card"] == 1

    def test_scrub_credit_card_no_separator(self):
        """Credit card without separators is redacted."""
        text = "Card: 4111111111111111"
        scrubbed, counts = scrub_pii(text)
        assert "4111111111111111" not in scrubbed

    # -- IP Address --

    def test_scrub_ip_address(self):
        """IP address is redacted."""
        text = "Server at 192.168.1.100"
        scrubbed, counts = scrub_pii(text)
        assert "192.168.1.100" not in scrubbed
        assert counts["ip_address"] == 1

    def test_scrub_ip_localhost(self):
        """Localhost IP is redacted."""
        text = "Connect to 127.0.0.1"
        scrubbed, counts = scrub_pii(text)
        assert "127.0.0.1" not in scrubbed

    def test_scrub_ip_max_values(self):
        """IP with max octet values is redacted."""
        text = "IP: 255.255.255.255"
        scrubbed, counts = scrub_pii(text)
        assert "255.255.255.255" not in scrubbed

    # -- Mixed --

    def test_scrub_mixed_pii(self):
        """Multiple PII types in one text are all redacted."""
        text = (
            "Name: Alice, SSN: 123-45-6789, "
            "Email: alice@example.com, Phone: 555-123-4567"
        )
        scrubbed, counts = scrub_pii(text)
        assert "123-45-6789" not in scrubbed
        assert "alice@example.com" not in scrubbed
        assert "555-123-4567" not in scrubbed
        assert counts.get("ssn", 0) >= 1
        assert counts.get("email", 0) >= 1
        assert counts.get("phone", 0) >= 1

    def test_scrub_clean_text(self):
        """Text with no PII returns unchanged text and empty counts."""
        text = "This is a clean document about machine learning."
        scrubbed, counts = scrub_pii(text)
        assert scrubbed == text
        assert counts == {}

    def test_scrub_custom_replacement(self):
        """Custom replacement string is used."""
        text = "SSN: 123-45-6789"
        scrubbed, counts = scrub_pii(text, replacement="***")
        assert "123-45-6789" not in scrubbed
        assert "***" in scrubbed
        assert "[REDACTED]" not in scrubbed

    def test_scrub_empty_text(self):
        """Empty text returns empty text and no counts."""
        scrubbed, counts = scrub_pii("")
        assert scrubbed == ""
        assert counts == {}

    def test_scrub_preserves_non_pii(self):
        """Non-PII content is preserved after scrubbing."""
        text = "Important: SSN 123-45-6789 was leaked."
        scrubbed, _ = scrub_pii(text)
        assert "Important:" in scrubbed
        assert "was leaked." in scrubbed


# ---------------------------------------------------------------------------
# detect_pii
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# PII_PATTERNS
# ---------------------------------------------------------------------------


class TestPiiPatterns:
    """Tests for the PII_PATTERNS dict."""

    def test_all_expected_types(self):
        """All expected PII types are defined."""
        expected = {"ssn", "email", "phone", "credit_card", "ip_address"}
        assert set(PII_PATTERNS.keys()) == expected

    def test_patterns_are_compiled(self):
        """All patterns are compiled regex objects."""
        import re
        for name, pattern in PII_PATTERNS.items():
            assert isinstance(pattern, re.Pattern), f"{name} is not compiled"


class TestStandardsDocumentsStayReadable:
    """Clause and section numbers in compliance documents are not personal data."""

    def test_dfars_clause_numbers_survive(self):
        text = ("DFARS 252.204-7012, 252.204-7021 and 252.239-7010 apply. "
                "Level 1 252.204-7020")

        assert scrub_pii(text) == (text, {})

    def test_phone_numbers_are_still_removed(self):
        for number in ("(555) 204-7012", "555-204-7012", "555.204.7012",
                       "252-204-7012", "252.204.7012", "+1 555 204 7012"):
            scrubbed, counts = scrub_pii(f"Call {number} today")

            assert number not in scrubbed and counts == {"phone": 1}, number

    def test_section_numbers_and_object_identifiers_survive(self):
        text = "See 4.2.2.1 and 3.1.2.4; the OID is 2.16.840.1.101.3.6.1."

        assert scrub_pii(text) == (text, {})

    def test_addresses_are_still_removed(self):
        for address in ("10.20.30.40", "192.168.1.1", "172.16.0.5", "127.0.0.1"):
            scrubbed, counts = scrub_pii(f"The host is {address}.")

            assert address not in scrubbed and counts == {"ip_address": 1}, address

    def test_a_clause_number_in_brackets_survives(self):
        for text in ("See (252.204-7012).", "the clause(252.204-7012) applies"):
            assert scrub_pii(text) == (text, {}), text

    def test_an_address_written_with_its_port_is_removed(self):
        # The form tcpdump and netstat print.
        scrubbed, counts = scrub_pii("src 10.20.30.40.51234 > 192.168.1.1.443")

        assert "10.20.30.40" not in scrubbed and "192.168.1.1" not in scrubbed
        assert counts == {"ip_address": 2}


def test_a_long_chain_of_addresses_does_not_eat_memory():
    """A repeat that could backtrack keeps state for every address in the chain."""
    text = "a@example.co_" * 100_000
    tracemalloc.start()
    try:
        scrubbed, counts = scrub_pii(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert counts["email"] == 1
    assert "example" not in scrubbed
    assert peak < 6 * len(text)


class TestFormsBeyondTheFixedShapes:
    """Each needs more than its shape to count: a label, a parse, a checksum or a plus sign. All values are made up."""

    @pytest.mark.parametrize(("text", "masked"), [
        ("SSN: 123456789 on file", "SSN: [REDACTED] on file"),
        ("Social Security Number 123 45 6789.", "Social Security Number [REDACTED]."),
        ("social security no. is 123456789", "social security no. is [REDACTED]"),
        ("Server at 2001:db8::ff00:42:8329 replied", "Server at [REDACTED] replied"),
        ("Link local fe80::1ff:fe23:4567:890a.", "Link local [REDACTED]."),
        ("Mapped ::ffff:10.1.2.3 here", "Mapped [REDACTED] here"),
        ("Call +44 20 7946 0958 today", "Call [REDACTED] today"),
        ("Call +33-1-23-45-67-89.", "Call [REDACTED]."),
        ("Amex 3782 822463 10005 expired", "Amex [REDACTED] expired"),
        ("Amex 371449635398431", "Amex [REDACTED]"),
    ])
    def test_it_is_masked(self, text, masked):
        assert scrub_pii(text)[0] == masked

    @pytest.mark.parametrize("text", [
        "Part 123456789 is in stock",                  # nine digits without the label
        "The SSN field holds 12 characters",
        "Meet at 12:30:45 sharp",
        "MAC aa:bb:cc:dd:ee:ff seen",
        "impl Add::add for Money",                     # all letters are hex digits, and there is no number
        "Ratio is 3:1 and std::vector is used",
        "Write it as 1::2 in the config",              # parses as an address; nobody has one that short
        "The budget grew by +12000000",                # eight digits
        "Offset +0200 applies",
        "Order 378282246310006 shipped",               # fifteen digits that fail the card checksum
        "Total 123456789012345",
    ])
    def test_what_only_looks_like_it_stays(self, text):
        assert scrub_pii(text) == (text, {})

    def test_each_is_counted_under_its_kind(self):
        text = "SSN 123456789, +44 20 7946 0958, 2001:db8::1, 3782 822463 10005"
        assert scrub_pii(text)[1] == {"ssn": 1, "phone": 1, "ip_address": 1, "credit_card": 1}


class TestWhatTheNewFormsMustNotBreak:
    """All values are made up."""

    def test_long_digit_runs_after_a_plus_take_no_time(self):
        text = ("+" + "7" * 60 + "x ") * 500
        started = time.perf_counter()
        scrub_pii(text)
        assert time.perf_counter() - started < 2

    @pytest.mark.parametrize("text", [
        "+33 1 23 45 67 89 123-45-6789",
        "+27 11 555 0100 10.1.2.3",
        "jane.+447700900123@example.com",
    ])
    def test_nothing_of_two_that_run_into_each_other_is_left(self, text):
        assert scrub_pii(text)[0] == "[REDACTED]"

    @pytest.mark.parametrize(("text", "masked"), [
        ("+44 20 7946 0958 2025 was the year", "[REDACTED] 2025 was the year"),
        ("Call +44\u00a020\u00a07946\u00a00958 now", "Call [REDACTED] now"),
        ("Call +44 20\u20137946\u20130958 now", "Call [REDACTED] now"),
        ("Call +49 30/9018 2041 now", "Call [REDACTED] now"),
        ("Call +44 (0)20 7946 0958 now", "Call [REDACTED] now"),
        ("Call +33.1.23.45.67.89 now", "Call [REDACTED] now"),
        ("Call +442079460958 now", "Call [REDACTED] now"),
    ])
    def test_other_ways_to_write_a_number(self, text, masked):
        assert scrub_pii(text)[0] == masked

    @pytest.mark.parametrize("text", [
        "tokens[::100] and data[::256, :] and x[::1000] and a[1::100]",
        "fe80::/10, 2001:db8::/32, fc00::/7, ff02::1 and 64:ff9b::/96",
        "2001:db8:abcd::/48",
        "shift +9.806650000 m/s2",
        "+3.141592653 V at +48.85837009 north",
        "about +100 000 000 000 rows",
        "build +20240115123045 passed",
        "+2024-01-15 12:00:01 started",
        "ratio 0.378282246310005",
        "sha ab378282246310005cd",
    ])
    def test_technical_text_stays(self, text):
        assert scrub_pii(text) == (text, {})

    @pytest.mark.parametrize("text", [
        "Social Security Number (SSN): 123456789",
        "SSN (123456789)",
        "SSN number: 123456789",
        '"ssn": "123456789"',
        "ssn = '123456789'",
        "employee_ssn=123456789",
        "SSNs: 123456789",
        "SSN,123456789",
        "| SSN | 123456789 |",
    ])
    def test_a_labelled_number_in_other_dress(self, text):
        masked, counts = scrub_pii(text)
        assert (masked, counts) == (text.replace("123456789", "[REDACTED]"), {"ssn": 1})

    @pytest.mark.parametrize(("text", "masked"), [
        ("IP:2001:db8::ff00:42:8329", "IP:[REDACTED]"),
        ("src:fe80::1ff:fe23:4567:890a", "src:[REDACTED]"),
        ("ip6:2001:db8::1", "ip6:[REDACTED]"),
        ("client 2001:db8::ff00:42:8329: connection refused", "client [REDACTED]: connection refused"),
        ("host_2001:db8::1", "host_[REDACTED]"),
        ("on 2001:db8::ff00:42:8329/64", "on [REDACTED]/64"),
    ])
    def test_an_address_beside_punctuation(self, text, masked):
        assert scrub_pii(text)[0] == masked


class TestASecondLook:
    """All values are made up."""

    def test_a_long_log_takes_no_longer_for_each_line_than_a_short_one(self):
        line = '10.1.2.3 - - [30/Dec/2026] "GET /index.html HTTP/1.1" 200 5123 user@example.com\n'
        text = line * 25_000  # 2 MB
        started = time.perf_counter()
        masked, counts = scrub_pii(text)
        assert time.perf_counter() - started < 3
        assert counts == {"ip_address": 25_000, "email": 25_000}
        assert "example" not in masked

    @pytest.mark.parametrize("number", [
        "+447911 123456", "+4420 7946 0958", "+49301 234567", "+33123 456789", "+919876-543210",
    ])
    def test_a_number_with_the_area_written_into_the_country_code(self, number):
        assert scrub_pii(f"Call {number} now")[0] == "Call [REDACTED] now"

    @pytest.mark.parametrize(("text", "masked"), [
        ("+44 20 7946 0958 2.5 hours", "[REDACTED] 2.5 hours"),
        ("+44 20 7946 0958 24.7", "[REDACTED] 24.7"),
        ("Call (+44) 20 7946 0958 now", "Call ([REDACTED] now"),
    ])
    def test_what_stands_around_a_number(self, text, masked):
        assert scrub_pii(text)[0] == masked

    @pytest.mark.parametrize("text", [
        "+20240115 123045 started",
        "+2024/01/15 12:00 started",
        "key A1B2:C3D4:E5F6:0718:293A:4B5C:6D7E:8F90:1122:3344",
        "key A1B2:C3D4:E5F6:0718:293A:4B5C:6D7E:8F90:1122",
        "sha 3f:a9:00:1b:c2:7d:e4:55:9a:0f:31:88:6c:d2:4e:b7:10:aa:5d:93",
    ])
    def test_more_that_stays(self, text):
        assert scrub_pii(text) == (text, {})


@pytest.mark.parametrize("text, masked", [
    ("peer 2001:0db8:85a3:0000:0000:8a2e:0370:7334:8080 up", "peer [REDACTED]:8080 up"),
    ("to fe80:0000:0000:0000:01ff:fe23:4567:890a:443.", "to [REDACTED]:443."),
    ("IP:2001:db8:1:2:3:4:5:6:22, then retry", "IP:[REDACTED]:22, then retry"),
    ("via FD12:3456:789a:0001:0000:0000:0000:0001:5432", "via [REDACTED]:5432"),
])
def test_a_full_address_with_its_port_after_it(text, masked):
    assert scrub_pii(text) == (masked, {"ip_address": 1})


@pytest.mark.parametrize("text", [
    "aaaa:bbbb:cccc:dddd:eeee:ffff:aaaa:bbbb:1234:5678",        # ten groups: a longer list, not an address
    "key 1f:2e:3d:4c:5b:6a:79:88:97:a6:b5:c4:d3:e2:f1:00 ok",   # a fingerprint
    "rows 1001:1002:1003:1004:1005:1006:1007:1008:1009:1010",
])
def test_a_longer_list_is_not_an_address_with_a_port(text):
    assert scrub_pii(text) == (text, {})


@pytest.mark.parametrize("text", [
    "3000:3001:3002:3003:3004:3005:3006:3007:3008",   # ports, or any list of nine numbers
    "2024:01:02:03:04:05:06:07:08",
])
def test_nine_numbers_in_a_row_are_not_an_address(text):
    assert scrub_pii(text) == (text, {})


@pytest.mark.parametrize("text, masked", [
    ("at 2001:4860:4860:0000:0000:0000:0000:8888:443", "at [REDACTED]:443"),   # no hex letter
    ("at 2001:db8:1:2:3:4:5:6:8080.Done", "at [REDACTED]:8080.Done"),
])
def test_an_address_with_a_port_in_other_surroundings(text, masked):
    assert scrub_pii(text) == (masked, {"ip_address": 1})
