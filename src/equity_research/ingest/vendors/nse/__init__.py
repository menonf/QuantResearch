"""NSE Indices (niftyindices.com, nseindia.com): the Nifty 500's own history, from the files NSE publishes.

LSEG answers no Indian index membership, so our India 500 is derived by rule (vendor ``repository``). NSE Indices
publishes what the index really held, in pieces that overlap:

* the change file ``IndexInclExcl.xls`` - every inclusion and exclusion, by company name, 1998-08 to 2020-09;
* monthly constituent lists (symbol, name, weight), April 2013 to March 2022, CSV then PDF inside a zip a month;
* press releases since, one for each change: a semi-annual review, a replacement after a merger or a suspension, a
  demerger's temporary dummy and its exclusion;
* the list CSV (name, symbol, ISIN) - today's from NSE, earlier ones as the Internet Archive kept them (2006-2026);
* NSE's symbol-change and name-change files, which tie a company's names and symbols over time.

* :mod:`.client` - the only module downloading them;
* :mod:`.normalize` - each file -> rows (pure);
* :mod:`.history` - those rows -> membership spells of our listings: names, symbols and ISINs resolved to listings,
  the events replayed, each list checked against the replay (pure).

NSE's files say "not to be used for any commercial purpose": they are research reference here, never redistributed.
"""

VENDOR = "nse"
