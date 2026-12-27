"""How NIST prints what a publication is and what replaced it, for the invented texts of the tests."""


def quoted(number, site="https://doi.org"):
    """What NIST prints on every page of a publication, "SP.800-88r2" for example. Others repeat it."""
    return f"This publication is available free of charge from: {site}/10.6028/NIST.{number}"


def address(number, site="https://doi.org"):
    """The same on its title page, with what only stands there."""
    return f"{quoted(number, site)} May 2024 U.S. Department of Commerce"


def replaced(written, number):
    """The publication history: the older one as it is *written*, and its *number* in its address."""
    return ("Publication History Approved by the NIST Editorial Review Board on 2024-04-23 "
            f"Supersedes {written} https://doi.org/10.6028/NIST.{number} How to Cite")


def withdrawn(written):
    """The notice that NIST puts in front of a publication, here without what replaced it."""
    return ("Withdrawn NIST Technical Series Publication Warning Notice The attached publication has been "
            f"withdrawn (archived). Withdrawn Publication Series/Number {written} Title")


def withdrawn_draft(number, status="Final"):
    """The notice in front of a draft, with the publication that followed it."""
    return ("Withdrawn Draft Warning Notice The attached draft document has been withdrawn and is provided "
            "solely for historical purposes. It has been followed by the document identified below. "
            f"The attached draft document is followed by: Status {status} Series/Number {number} Title")


def fips(number, edition, text, replaces=None):
    """A FIPS whose *text* says something, with the edition that it *replaces* on its cover."""
    cover = f" (Supersedes FIPS PUB {number}-{replaces})" if replaces else ""
    return (f"FIPS PUB {number}-{edition} FEDERAL INFORMATION PROCESSING STANDARDS PUBLICATION{cover} "
            f"{address(f'FIPS.{number}-{edition}')}. {text}")


R2 = ("NIST Special Publication 800-171 Revision 2 Protecting Controlled Unclassified Information "
      + address("SP.800-171r2"))
R3 = (
    "NIST Special Publication 800 NIST SP 800-171r3 Protecting Controlled Unclassified Information "
    f"{address('SP.800-171r3')} "
    "Nor should these guidelines be interpreted as altering or superseding the existing authorities "
    f"of the Secretary of Commerce. {replaced('NIST Special Publication 800-171r2 (February 2020)', 'SP.800-171r2')}"
)
