"""Numbers and editions of publications, in every form that titles, file names and text use."""
import pytest

from forge.cleanup.publications import (
    Publication, identity, named, own_number, predecessor, still_required,
)
from tests.nist_forms import address as at
from tests.nist_forms import quoted, replaced, withdrawn_draft

NIST_NOTICE = (
    "Date updated: May 14, 2024 Withdrawn NIST Technical Series Publication Warning Notice "
    "The attached publication has been withdrawn (archived), and is provided solely for "
    "historical purposes. Withdrawn Publication Series/Number NIST SP 800-171r2 Title Protecting CUI"
)


def names(text):
    return [str(publication) for publication, _, _ in named(text)]


@pytest.mark.parametrize("text, written", [
    ("NIST SP 800-171r2", "NIST SP 800-171 Rev. 2"),
    ("NIST Special Publication 800-171\nRevision 2", "NIST SP 800-171 Rev. 2"),
    ("NIST Special Publication (SP) 800-61, Rev. 2", "NIST SP 800-61 Rev. 2"),
    ("SP 800-53 R5", "NIST SP 800-53 Rev. 5"),
    ("NIST_SP_800-171_Rev2.pdf", "NIST SP 800-171 Rev. 2"),
    ("NIST.SP.800-53Ar5.pdf", "NIST SP 800-53A Rev. 5"),
    ("nistspecialpublication800-88r1.pdf", "NIST SP 800-88 Rev. 1"),
    ("NIST_SP_800-171A_Rev3.pdf", "NIST SP 800-171A Rev. 3"),
    ("NIST 800-34, Rev 1 Contingency Planning", "NIST SP 800-34 Rev. 1"),
    ("NIST SP 800- 171r3", "NIST SP 800-171 Rev. 3"),  # broken over two lines in the PDF
    ("SP 800\u2011171 Rev. 2", "NIST SP 800-171 Rev. 2"),  # a non-breaking hyphen
    ("SP 800\u2013171 Rev. 2", "NIST SP 800-171 Rev. 2"),  # an en dash
    ("NIST SP 800-63B-4", "NIST SP 800-63B Rev. 4"),
    ("NIST SP 800-60 Volume II Revision 1", "NIST SP 800-60 Vol. 2 Rev. 1"),
    ("NIST_SP_800-60_Vol1.pdf", "NIST SP 800-60 Vol. 1"),
    ("NIST.SP.800-57pt1r5", "NIST SP 800-57 Part 1 Rev. 5"),
    ("SP 800-53 requirements", "NIST SP 800-53"),
    ("SP 800-171 3.1.1", "NIST SP 800-171"),
    ("(Supersedes FIPS PUB 140-2)", "FIPS 140-2"),
    ("NIST.FIPS.140-3.pdf", "FIPS 140-3"),
    ("FIPS 199, Standards for", "FIPS 199"),
    ("DOD INSTRUCTION 5200.48", "DoDI 5200.48"),
    ("DoDI_8582.01_CUI.pdf", "DoDI 8582.01"),
    ("DoD Manual 5200.01, Volume 4", "DoDM 5200.01 Vol. 4"),
    ("SP 800\u00ad171 Rev. 2", "NIST SP 800-171 Rev. 2"),  # a hyphen that only shows at the end of a line
    ("NIST_SP_800_171_Rev2.pdf", "NIST SP 800-171 Rev. 2"),
    ("NIST_800_53A.pdf", "NIST SP 800-53A"),
    ("nist_sp_800-171a.pdf", "NIST SP 800-171A"),
    ("dodi 5200.48", "DoDI 5200.48"),
])
def test_it_is_recognised(text, written):
    assert names(text) == [written]


@pytest.mark.parametrize("text", [
    "Call 800-555-1234.", "NIST Special Publication 800", "chapter 800-53", "sp. 800 53",
    "Version 2.13", "FIPS 1402", "DoD CIO", "WASP 800-171", "Call 1-800-171 Rev 2.", "Form 1800-171 r2",
    "800-171 Rev 2 SSP.docx", "800-53Ar5.pdf", "800-12 Rev 1 bracket.dwg",
    "NIST_2024-12-01_Meeting_Notes.txt", "NIST 2024-12", "Notes for NIST, 2023-01-31", "NIST_2024_12_01.txt",
])
def test_nothing_else_is(text):
    assert names(text) == []


def test_a_letter_a_volume_or_an_edition_makes_another_publication():
    same = {Publication("NIST SP 800-171", 2)}
    assert {p for p, _, _ in named("SP 800-171r2, NIST SP 800-171 Revision 2")} == same
    others = "SP 800-171, SP 800-171r3, SP 800-171Ar2, SP 800-172r2, SP 800-171v1r2"
    assert not same & {p for p, _, _ in named(others)}


class TestWhatADocumentIs:
    @pytest.mark.parametrize("title, source, text, written", [
        ("Guidelines for Media Sanitization", "NIST_SP_800-88_Rev2.pdf", "", "NIST SP 800-88 Rev. 2"),
        (" FIPS 200, Minimum Security Requirements", "FIPS_200.pdf", "", "FIPS 200"),
        (" NIST SP 800-60 Volume I Revision 1, Volume I: Guide", "NIST_SP_800-60_Vol1.pdf", "",
         "NIST SP 800-60 Vol. 1 Rev. 1"),
        ('DoD Instruction 8582.01 "Security of Non-DoD Systems"', "DoDI_8582.01_CUI.pdf", "",
         "DoDI 8582.01"),
        ("Enhanced Requirements: A Supplement to NIST Special Publication 800-171",
         "NIST_SP_800-172.pdf", "", "NIST SP 800-172"),
        ("Media Sanitization", "scan-17.pdf", "NIST Special Publication 800-88 Revision 1 Guidelines",
         "NIST SP 800-88 Rev. 1"),
        ("Media Sanitization", "scan-18.pdf", "NIST Special Publication 800 NIST SP 800-88r2 Guide",
         "NIST SP 800-88 Rev. 2"),
        ("Protecting CUI", "scan-19.pdf", NIST_NOTICE, "NIST SP 800-171 Rev. 2"),
        ("Protecting CUI", "scan-20.pdf", "NIST SP 800-171r3 ipd Protecting CUI", "NIST SP 800-171 Rev. 3"),
        ("Security Requirements", "NIST.FIPS.140-2.pdf", "", "FIPS 140-2"),  # as NIST names its files
        ("NIST FIPS PUB 199", "scan-21.pdf", "", "FIPS 199"),
        # The name leaves the edition out, and the document itself does not.
        ("NIST SP 800-171", "cui.pdf", NIST_NOTICE, "NIST SP 800-171 Rev. 2"),
        ("Protecting CUI", "SP800-171.pdf", "NIST Special Publication 800-171 Revision 2 Protecting CUI",
         "NIST SP 800-171 Rev. 2"),
        ("NIST SP 800-171", "cui.pdf", "NIST SP 800-172r2 is a supplement.", "NIST SP 800-171"),
        ("NIST SP 800-171", "cui.pdf", "NIST SP 800-172r2 Enhanced Requirements", "NIST SP 800-171"),
        ("NIST SP 800-171 Rev. 2", "cui.pdf", "NIST SP 800-171 Revision 3 Protecting CUI", "NIST SP 800-171 Rev. 2"),
        ("NIST SP 800-171", "cui.pdf", "It has requirements of NIST SP 800-171r2 in it.", "NIST SP 800-171"),
    ])
    def test_by_its_name_or_else_by_how_it_opens(self, title, source, text, written):
        assert str(identity(title, source, text)) == written

    @pytest.mark.parametrize("title, source, text", [
        ("Frequently Asked Questions: Initial Public Draft NIST SP 800-171, Revision 3",
         "NIST_SP800-171_Rev3_FAQ.pdf", ""),
        ("NIST MEP Handbook For Assessing NIST SP 800-171", "NIST_MEP_Handbook_SP800-171.pdf", ""),
        ("Organization-Defined Parameters", "CMMC_OrgDefined_Params_NIST800-171.pdf", ""),
        ("Guidance", "memo.pdf", "Implementing the Requirements of NIST SP 800-171 Rev. 1"),
        ("NIST SP 800-88 Rev. 1", "NIST_SP_800-88_Rev2.pdf", ""),  # the names contradict each other
        ("Password Policy", "policy.pdf", "Passwords expire."),
        ("CUI Guide", "guide.docx", "NIST SP 800-171 Rev. 2 and its appendices apply to contractors."),
        ("CUI Guide", "guide.docx", "NIST SP 800-171 Rev. 2, which contractors must meet, has 110 parts."),
        # A memo that quotes NIST's notice.
        ("Security notice", "memo.pdf", "From: Security Team. To: All staff. " * 9 + NIST_NOTICE),
        # A line, a page or the title page out of a publication.
        ("Media Worksheet", "worksheet.docx", f"One line for each disk. {quoted('SP.800-88r1')}"),
        ("Disposal Procedure", "disposal.docx",
         f"Our contract asks for this: NIST SP 800-88r1 Media Sanitization {at('SP.800-88r1')}"),
        ("Encryption Policy", "encryption.docx",
         f"We buy validated modules. FIPS PUB 140-3 (Supersedes FIPS PUB 140-2) {at('FIPS.140-3')}"),
    ])
    def test_a_document_about_a_publication_is_not_that_publication(self, title, source, text):
        assert identity(title, source, text) is None


class TestWhatADocumentSaysItIs:
    """In its publisher's own form, which a document about it does not have."""

    @pytest.mark.parametrize("title, source", [
        ("Protecting CUI", "01_NIST.SP.800-171r2.pdf"),
        ("Protecting CUI", "2020-02-21 NIST SP 800-171r2.pdf"),
        ("Protecting CUI", "CMMC L2 - NIST SP 800-171 Rev 2.pdf"),
        ("Protecting CUI", "Final_NIST_SP_800-171_Rev2.pdf"),
        ("Protecting CUI", "CUI requirements (NIST SP 800-171r2).pdf"),
        ("Protecting CUI (NIST SP 800-171 Rev. 2)", "NIST.SP.800-171r2.pdf"),
        ("CUI requirements, NIST SP 800-171r2", "NIST.SP.800-171r2.pdf"),
        ("NIST SP 800-171 Rev. 3", "NIST_SP_800-172.pdf"),
    ])
    @pytest.mark.parametrize("opening", [
        NIST_NOTICE, f"NIST Special Publication 800-171 Revision 2 PROTECTING CUI {at('SP.800-171r2')}"])
    def test_that_counts_whatever_it_is_called(self, title, source, opening):
        assert identity(title, source, opening) == own_number(opening) == Publication("NIST SP 800-171", 2)

    @pytest.mark.parametrize("opening, written", [
        (f"NIST Special Publication 800-88 Revision 1 {at('SP.800-88r1', 'http://dx.doi.org')}",
         "NIST SP 800-88 Rev. 1"),
        (f"NIST SP 800-171A {at('SP.800-171A')}", "NIST SP 800-171A"),
        (f"NIST Special Publication 800-57 Part 1 Revision 5 {at('SP.800-57pt1r5')}",
         "NIST SP 800-57 Part 1 Rev. 5"),
        # The cover has the address without the rest, and a line can end inside of it.
        (f"NIST Special Publication 800 NIST SP 800-171r3 {quoted('SP.800-171r3')} NIST SP 800-171r3 "
         f"{at('SP.800- 171r3')}", "NIST SP 800-171 Rev. 3"),
        (f"FIPS PUB 140-3 (Supersedes FIPS PUB 140-2) {at('FIPS.140-3')}", "FIPS 140-3"),
        (f"FIPS PUB 140-3 {quoted('FIPS.140-3')} March 22, 2019 U.S. Department of Commerce", "FIPS 140-3"),
        (f"NIST SP 800-171r2 {quoted('SP.800-171r2')} February 2020 INCLUDES UPDATES AS OF 01-28-2021; "
         "SEE PAGE X U.S. Department of Commerce", "NIST SP 800-171 Rev. 2"),
        # The notice names the publication behind it, and also gives the address of the next one.
        (f"{NIST_NOTICE} URL/DOI https://doi.org/10.6028/NIST.SP.800-171r3 {at('SP.800-171r2')}",
         "NIST SP 800-171 Rev. 2"),
        ("DOD INSTRUCTION 5200.48 CONTROLLED UNCLASSIFIED INFORMATION (CUI) Originating Component: Office",
         "DoDI 5200.48"),
        # Its introduction can tell how it came about.
        (f"NIST SP 800-171r3 {at('SP.800-171r3')} {'Authors. ' * 30}The initial public draft had more.",
         "NIST SP 800-171 Rev. 3"),
    ])
    def test_these_are_the_forms(self, opening, written):
        assert str(own_number(opening)) == written

    @pytest.mark.parametrize("title, source, opening", [
        ("NIST SP 800-171 Self-Assessment Handbook", "NIST_SP_800-171.pdf", f"NIST Handbook 162 {at('HB.162')}"),
        ("Protecting CUI", "NIST_SP_800-171_Rev3_Primer.pdf", f"NIST Special Publication 1318 {at('SP.1318')}"),
    ])
    def test_it_can_say_that_it_is_something_else(self, title, source, opening):
        assert identity(title, source, opening) is None

    @pytest.mark.parametrize("opening", [
        "", "NIST SP 800-88 Rev. 2 Guidelines for Media Sanitization", "NIST SP 800-88 Rev. 2 Summary",
        "SP 800-88r2 is available free of charge from: https://doi.org/10.6028/NIST.SP.800-88r2",
        "DoD Instruction 5200.48 Summary What the new instruction says, on one page.",
        *(f"NIST SP 800-88r2 {at(f'SP.800-88r2{stage}')}" for stage in (
            ".ipd", ".fpd", ".2pd", ".iwd", ".iprd", "-draft", "-draft2")),
        f"NIST SP 800-88r2 {'Authors. ' * 40}{at('SP.800-88r2.ipd')}",
        # What a document about it can have as well.
        f"NIST SP 800-88 Rev. 2 Summary On one page. {quoted('SP.800-88r2')}",
        f"NIST SP 800-88 Rev. 2 Summary {at('SP.800-88r2').replace('U.S.', f'{'Clear. ' * 20}U.S.')}",
        f"NIST SP 800-88 Rev. 2 Summary {quoted('SP.800-88r2')} NIST is part of the U.S. Department of Commerce.",
        f"NIST SP 800-88 Rev. 2 Summary {quoted('SP.800-88r2')} Updated 2026 U.S. Department of Commerce",
        f"NIST SP 800-88 Rev. 2 Summary {'Clear. ' * 300}{at('SP.800-88r2')}",
        f"NIST SP 800-88 Rev. 2 Transition Guide What it replaced: {at('SP.800-88r1')}",
        f"Disposal Procedure We follow NIST SP 800-88r2 {at('SP.800-88r2')}",
        withdrawn_draft("NIST SP 800-171r3"),
        f"NIST SP 800-88r2 (DRAFT) Media Sanitization {at('SP.800-88r2')}",
        "DOD INSTRUCTION 5200.48 DRAFT, FOR COORDINATION ONLY Originating Component: Office",
        NIST_NOTICE.replace("NIST SP 800-171r2 Title", "NISTIR 7621 Title The basics of NIST SP 800-171r2,"),
    ])
    def test_these_do_not_say_it(self, opening):
        assert own_number(opening) is None

    @pytest.mark.parametrize("opening", [
        at("SP.800-171r3.fpd"),  # a draft
        f"NIST SP 800-171r3 {at('SP.800-171r3May')}",  # not to be read
        f"Protecting CUI {quoted('SP.800-53r5')}",
        f"Protecting CUI {at('SP.800-53r5')}",
    ])
    def test_without_it_a_document_still_goes_by_its_name(self, opening):
        assert identity("Protecting CUI", "NIST.SP.800-171r3.pdf", opening) == Publication("NIST SP 800-171", 3)

    @pytest.mark.parametrize("stage", ["ipd", "fpd", "iwd", "iprd"])
    def test_a_draft_without_a_name_goes_by_how_it_opens(self, stage):
        assert identity("Protecting CUI", "scan.pdf", f"NIST SP 800-171r3 {stage} Protecting CUI") == (
            Publication("NIST SP 800-171", 3))


APPROVED = "Publication History Approved by the NIST Editorial Review Board on 2025-09-12"


class TestWhatADocumentSaysItReplaced:
    @pytest.mark.parametrize("opening, written", [
        (replaced("NIST SP 800-88r1 (Revision 1) (December 2014)", "SP.800-88r1"), "NIST SP 800-88 Rev. 1"),
        (replaced("NIST Special Publication 800-171r2 (February 2020; Includes updates as of 01-28-2021)",
                  "SP.800-171r2"), "NIST SP 800-171 Rev. 2"),
        (replaced("NIST Special Publication 800-171A (June 2018)", "SP.800-171A"), "NIST SP 800-171A"),
        ("FIPS PUB 140-3 FEDERAL INFORMATION PROCESSING STANDARDS PUBLICATION (Supersedes FIPS PUB 140-2) "
         "SECURITY REQUIREMENTS", "FIPS 140-2"),
        ("FIPS PUB 201-3 Federal Information Processing Standards Publication (Supersedes FIPS 201-2) Personal",
         "FIPS 201-2"),
    ])
    def test_nist_records_it_in_two_places(self, opening, written):
        assert str(predecessor(opening)) == written

    @pytest.mark.parametrize("opening", [
        "", APPROVED, "This publication supersedes NIST SP 800-53 Rev. 5.",
        "This standard supersedes FIPS 140-2, Security Requirements for Cryptographic Modules, in its entirety.",
        "Once final, it supersedes NIST SP 800-53 Rev. 5 https://doi.org/10.6028/NIST.SP.800-53r5",
        f"{APPROVED} Supersedes NIST SP 800-88r1", f"{APPROVED} Partially supersedes NIST SP 800-88r1 "
        "https://doi.org/10.6028/NIST.SP.800-88r1",
    ])
    def test_a_sentence_is_no_record(self, opening):
        assert predecessor(opening) is None


@pytest.mark.parametrize("publication, required_for", [
    (Publication("NIST SP 800-171", 2), "CMMC Level 2"),
    (Publication("NIST SP 800-171A"), "CMMC Level 2"),
    (Publication("NIST SP 800-171", 3), None),
    (Publication("NIST SP 800-171A", 3), None),
    (Publication("NIST SP 800-171"), None),
    (None, None),
])
def test_the_editions_that_cmmc_level_2_names_are_still_required(publication, required_for):
    assert still_required(publication) == required_for
