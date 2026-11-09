# Draft test questions for review

Drafted with AI help on Nov 8 from the cases in our data; every one needs a person's review
before it goes into the real set. For each question, check that it reads like something a
non-lawyer would ask, and that the listed cases really answer it. Edit
`data/eval/draft_questions.jsonl` (or redo a question with `unnamed eval add-questions`),
then copy the approved lines into `data/eval/questions.jsonl`.

| ID | Question | Cases that answer it | Review note |
|---|---|---|---|
| q001 | Can police stop and pat me down on the street without a warrant? | Terry v. Ohio, 392 U.S. 1; United States v. Sokolow, 490 U.S. 1 |  |
| q002 | When can police search a car without a warrant? | Carroll v. United States, 267 U.S. 132; United States v. Ross, 456 U.S. 798; New York v. Belton, 453 U.S. 454 |  |
| q003 | Do police have to tell me my rights before questioning me after an arrest? | Miranda v. Arizona, 384 U.S. 436; Stansbury v. California, 511 U.S. 318; California v. Beheler, 463 U.S. 1121; Rhode Island v. Innis, 446 U.S. 291 |  |
| q004 | Can evidence from an illegal search be used against me at trial? | Mapp v. Ohio, 367 U.S. 643; United States v. Leon, 468 U.S. 897; Nix v. Williams, 467 U.S. 431; Brown v. Illinois, 422 U.S. 590 |  |
| q005 | Can a statement from someone who won't testify be used against me in a criminal trial? | Crawford v. Washington, 541 U.S. 36; Ohio v. Roberts, 448 U.S. 56 | Neither retriever found Crawford for this wording; cases added by name. |
| q006 | What does a lawyer have to do badly before a conviction is thrown out for ineffective help? | Strickland v. Washington, 466 U.S. 668; Wiggins v. Smith, 539 U.S. 510 |  |
| q007 | Does the prosecution have to share evidence that could help the defendant? | Brady v. Maryland, 373 U.S. 83; United States v. Bagley, 473 U.S. 667 |  |
| q008 | Can I be tried twice for the same crime? | Brown v. Ohio, 432 U.S. 161; United States v. Halper, 490 U.S. 435; Grady v. Corbin, 495 U.S. 508; Benton v. Maryland, 395 U.S. 784 |  |
| q009 | Can a prosecutor strike jurors because of their race? | Batson v. Kentucky, 476 U.S. 79; Purkett v. Elem, 514 U.S. 765; Miller-El v. Dretke, 545 U.S. 231; Hernandez v. New York, 500 U.S. 352 |  |
| q010 | If a judge makes a mistake during a criminal trial, does the conviction automatically get reversed? | Chapman v. California, 386 U.S. 18; Kotteakos v. United States, 328 U.S. 750; Neder v. United States, 527 U.S. 1 |  |
| q011 | What does a public official have to prove to win a libel case? | New York Times Co. v. Sullivan, 376 U.S. 254; Curtis Publishing Co. v. Butts, 388 U.S. 130; Anderson v. Liberty Lobby, Inc., 477 U.S. 242 |  |
| q012 | When can the government limit speech in a public park or street? | Ward v. Rock Against Racism, 491 U.S. 781; Virginia State Board of Pharmacy v. Virginia Citizens Consumer Council, Inc., 425 U.S. 748; Cornelius v. NAACP Legal Defense & Educational Fund, Inc., 473 U.S. 788 |  |
| q013 | How much does a plaintiff have to say in a complaint to avoid dismissal? | Bell Atlantic Corp. v. Twombly, 550 U.S. 544; Ashcroft v. Iqbal, 556 U.S. 662; Tellabs, Inc. v. Makor Issues & Rights, Ltd., 551 U.S. 308 |  |
| q014 | When should a judge grant summary judgment? | Anderson v. Liberty Lobby, Inc., 477 U.S. 242; Celotex Corp. v. Catrett, 477 U.S. 317; Cortés-Irizarry v. Corporación Insular de Seguros, 111 F.3d 184; Knight v. U.S. Fire Insurance, 804 F.2d 9; Johnson v. Enron Corp., 906 F.2d 1234 |  |
| q015 | When can a court in one state hear a case against an out-of-state company? | International Shoe Co. v. Washington, 326 U.S. 310; Goodyear Dunlop Tires Operations, S. A. v. Brown, 180 L. Ed. 2d 796; Helicopteros Nacionales de Colombia, S. A. v. Hall, 466 U.S. 408; World-Wide Volkswagen Corp. v. Woodson, 444 U.S. 286 |  |
| q016 | Who has standing to sue in federal court? | Lujan v. Defenders of Wildlife, 504 U.S. 555; Simon v. Eastern Kentucky Welfare Rights Organization, 426 U.S. 26; Linda R. S. v. Richard D., 410 U.S. 614; Flast v. Cohen, 392 U.S. 83 |  |
| q017 | Can a state be sued in federal court by its own citizens? | Edelman v. Jordan, 415 U.S. 651; Pennhurst State School & Hospital v. Halderman, 465 U.S. 89; Hans v. Louisiana, 134 U.S. 1 |  |
| q018 | When can a government official be sued personally for violating someone's rights? | Kentucky v. Graham, 473 U.S. 159; Harlow v. Fitzgerald, 457 U.S. 800; Wilson v. Layne, 526 U.S. 603 |  |
| q019 | How does someone prove their employer discriminated against them without direct evidence? | McDonnell Douglas Corp. v. Green, 411 U.S. 792; Texas Department of Community Affairs v. Burdine, 450 U.S. 248; Reeves v. Sanderson Plumbing Products, Inc., 530 U.S. 133; St. Mary’s Honor Center v. Hicks, 509 U.S. 502 |  |
| q020 | When does workplace harassment become illegal? | Meritor Savings Bank v. Vinson, 477 U.S. 57; Oncale v. Sundowner Offshore Services, Inc., 523 U.S. 75; Quinn v. Green Tree Credit Corp., 159 F.3d 759; Singletary v. District of Columbia, 351 F.3d 519 |  |
| q021 | Can my employer punish me for complaining about discrimination? | Burlington Northern & Santa Fe Railway Co. v. White, 548 U.S. 53 | Weak search results; Burlington Northern v. White added by name. Check its passage answers this. |
| q022 | How does a court decide if a law treating people differently is constitutional? | Federal Communications Commission v. Beach Communications, Inc., 508 U.S. 307 | Only one clear source (rational basis). Consider rewording or dropping. |
| q023 | What process does the government owe someone before taking away their benefits? | Mathews v. Eldridge, 424 U.S. 319; Perry v. Sindermann, 408 U.S. 593 |  |
| q024 | When does a government regulation count as taking private property? | Pennsylvania Coal Co. v. Mahon, 260 U.S. 393; Lucas v. South Carolina Coastal Council, 505 U.S. 1003 |  |
| q025 | Can Congress regulate activity that happens inside just one state? | United States v. Lopez, 514 U.S. 549; United States v. Morrison, 529 U.S. 598 |  |
| q026 | Do federal courts apply state law in lawsuits between people from different states? | Erie Railroad v. Tompkins, 304 U.S. 64; Gasperini v. Center for Humanities, Inc., 518 U.S. 415 | Reworded from a preemption question that had no clear source. |
| q027 | Will a court enforce an agreement to arbitrate instead of going to court? | Moses H. Cone Memorial Hospital v. Mercury Construction Corp., 460 U.S. 1; Dean Witter Reynolds Inc. v. Byrd, 470 U.S. 213; Prima Paint Corp. v. Flood & Conklin Mfg. Co., 388 U.S. 395; First Options of Chicago, Inc. v. Kaplan, 514 U.S. 938; AT&T Technologies, Inc. v. Communications Workers, 475 U.S. 643 |  |
| q028 | What do you need to show to bring a class action? | Amchem Products, Inc. v. Windsor, 521 U.S. 591; DeBremaecker v. Short, 433 F.2d 733; Senter v. General Motors Corp., 532 F.2d 511 | Sources state the class requirements only loosely. Check. |
| q029 | What does an investor have to prove to win a securities fraud case? | Dura Pharmaceuticals, Inc. v. Broudo, 544 U.S. 336; Ernst & Ernst v. Hochfelder, 425 U.S. 185 |  |
| q030 | Is it always illegal for competitors to agree on prices? | National Collegiate Athletic Ass'n v. Board of Regents of the University of Oklahoma, 468 U.S. 85; Northern Pacific Railway Co. v. United States, 356 U.S. 1 |  |
| q031 | When is an invention too obvious to get a patent? | Graham v. John Deere Co., 383 U.S. 1; Anderson’s-Black Rock, Inc. v. Pavement Salvage Co., 396 U.S. 57; KSR International Co. v. Teleflex Inc., 550 U.S. 398 |  |
| q032 | Do prisoners have to use state courts before asking a federal court for habeas relief? | O’Sullivan v. Boerckel, 526 U.S. 838; Anderson v. Harless, 459 U.S. 4; Duncan v. Henry, 513 U.S. 364 |  |
| q033 | Are the federal sentencing guidelines mandatory for judges? | United States v. Booker, 543 U.S. 220; Rita v. United States, 551 U.S. 338; United States v. Hughes, 401 F.3d 540 |  |
| q034 | Can police enter a home to make an arrest without a warrant? | Payton v. New York, 445 U.S. 573; Steagald v. United States, 451 U.S. 204; Welsh v. Wisconsin, 466 U.S. 740; Brigham City v. Stuart, 547 U.S. 398 |  |
| q035 | Is a search legal if the person agrees to it? | Schneckloth v. Bustamonte, 412 U.S. 218 |  |
| q036 | Can a city be sued for a constitutional violation by one of its employees? | Monell v. Department of Social Services, 436 U.S. 658; City of Canton v. Harris, 489 U.S. 378; Board of the County Commissioners of Bryan County v. Brown, 520 U.S. 397; Pembaur v. City of Cincinnati, 475 U.S. 469 |  |
| q037 | Should courts defer to a federal agency's reading of a statute? | Chevron U. S. A. Inc. v. Natural Resources Defense Council, Inc., 467 U.S. 837; National Cable & Telecommunications Ass'n v. Brand X Internet Services, 545 U.S. 967; Koyo Seiko Co. v. United States, 36 F.3d 1565 |  |
| q038 | Can I sue again over a claim that was already decided in an earlier case? | Smalls v. United States, 471 F.3d 186 | Only one source (res judicata). Consider rewording or dropping. |
| q039 | How much evidence is enough to uphold a criminal conviction on appeal? | Jackson v. Virginia, 443 U.S. 307; United States v. Martinez, 430 F.3d 317; United States v. Newsome, 322 F.3d 328 |  |
| q040 | Can a public employee be fired for speaking out about a public issue? | Pickering v. Board of Education of Township High School District 205, 391 U.S. 563; Garcetti v. Ceballos, 547 U.S. 410; Rankin v. McPherson, 483 U.S. 378; Connick ex rel. Parish of Orleans v. Myers, 461 U.S. 138; City of San Diego v. Roe, 543 U.S. 77 |  |
| q041 | Does a defendant who can't afford a lawyer have the right to one? | Gideon v. Wainwright, 372 U.S. 335; Brewer v. Williams, 430 U.S. 387 | Gideon added by name. |
| q042 | Can students be punished for political speech at school? | Tinker v. Des Moines Independent Community School District, 393 U.S. 503; Bethel School District No. 403 v. Fraser, 478 U.S. 675; Hazelwood School District v. Kuhlmeier, 484 U.S. 260 |  |
| q043 | Does any fact that increases a criminal sentence have to be found by a jury? | Apprendi v. New Jersey, 530 U.S. 466; United States v. Page, 232 F.3d 536; United States v. Booker, 543 U.S. 220; Harris v. United States, 536 U.S. 545; United States v. Aguayo-Delgado, 220 F.3d 926; United States v. Nordby, 225 F.3d 1053 |  |
| q044 | Can a landlord in Texas charge a late fee on a residential lease? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q045 | What is the statute of limitations for medical malpractice in Ohio? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q046 | How do I file for a trademark on my bakery logo in Canada? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q047 | What is the capital of France? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q048 | How much child support will I have to pay in California? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q049 | Can I get my security deposit back in New York if I break my lease early? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q050 | How do I register a car I bought in Florida? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q051 | What are the divorce laws in Germany? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q052 | Is it legal to keep chickens in my backyard in Austin? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q053 | What is the speed limit on a residential street in Illinois? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q054 | How long does it take to get a U.S. passport? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q055 | What is the minimum wage in Washington State this year? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q056 | Can I make a will without a lawyer in Pennsylvania? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
| q057 | How do I start an LLC in Delaware? | none (unanswerable) | Unanswerable: state, foreign, or non-legal. Check nothing in the corpus answers it. |
