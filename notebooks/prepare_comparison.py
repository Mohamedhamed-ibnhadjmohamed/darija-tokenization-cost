"""Préparation du dataset de comparaison (étape 2).

Script simple et linéaire :
- on part de phrases réelles de TSAC (colonne darija_arabic) ;
- on part de phrases réelles de TUNIZI (colonne darija_arabizi) ;
- on ajoute une traduction française et la variante manuelle manquante.

Les traductions sont manuelles et NON vérifiées par un locuteur natif.

Ne pas utiliser ce script pour entraîner un modèle.
"""

import csv
from pathlib import Path

# Le script peut être lancé depuis la racine du projet ou depuis notebooks/.
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT_DIR = DATA / "comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 1. Charger les phrases réelles des datasets sources
# ----------------------------------------------------------------------
TSAC_FILES = [
    "train_pos.txt",
    "train_neg.txt",
    "test_pos.txt",
    "test_neg.txt",
]

tsac_phrases = set()
for nom in TSAC_FILES:
    chemin = DATA / "TSAC" / nom
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            tsac_phrases.add(ligne.strip())

tunizi_path = (
    DATA
    / "TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset"
    / "TUNIZI-Dataset.txt"
)
tunizi_phrases = set()
with open(tunizi_path, encoding="utf-8") as f:
    for ligne in f:
        if ";" in ligne:
            _, texte = ligne.strip().split(";", 1)
            tunizi_phrases.add(texte.strip())

# ----------------------------------------------------------------------
# 2. Triplets construits à partir de TSAC
#    (darija_arabic = phrase réelle de TSAC)
#    Le français et l'arabizi sont des traductions manuelles.
# ----------------------------------------------------------------------
triplets_tsac = [
    ("تبارك الله عليه", "Que Dieu le bénisse", "tbarak allah 3lih"),
    ("والله بكتني برافووووو واصل", "J'ai pleuré tellement j'étais content, bravo, continue", "wallah bkettni bravooo wasel"),
    ("احسن ممثل في ادوار الكول", "Le meilleur acteur dans tous les rôles", "a7sen momathel fi adwar el kol"),
    ("الرجل المناسب في المكان المناسب", "Le bon homme à la bonne place", "el rajel el mounasib fi el makan el mounasib"),
    ("محلا زينها هي", "Comme elle est belle", "ma7la zinha hiya"),
    ("كلام موزون و معقول", "Des paroles mesurées et raisonnables", "klam mawzoun w ma9oul"),
    ("ممثلة قديرة و انسانة راقية و رائقة", "Une actrice compétente et une personne distinguée et charmante", "momathla kidira w ensana rakia w raika"),
    ("جعفور معادش منك برشا في ها البلاد", "On n'en trouve plus beaucoup comme toi dans ce pays", "ja3four ma3adech menek barcha fi ha el bled"),
    ("اتقو الله في هدا الشهر الكريم", "Craignez Dieu dans ce mois béni", "itta9ou allah fi hada el chahr el karim"),
    ("جعفور واصل على نفس المنوال", "Continue sur la même voie", "ja3four wasel 3la nafs el manwal"),
    ("من أفضل البرامج.", "Parmi les meilleurs programmes", "men afdal el baramej"),
    ("لطفي يا معذبهم ديما فدلاك :v", "Lofti, toi qui les tourmentes toujours, on t'aime bien", "lofti ya mo3dhabhom dima fdelak"),
    ("تبارك الله عليكم", "Que Dieu vous bénisse", "tbarak allah 3likom"),
    ("فوزي بن كمرة يا معلم", "Fawzi Ben Kamra, quel maître", "fawzi ben kamra ya mo3allem"),
    ("انحبوها إناس", "On l'aime les gens", "nen7bouha ennas"),
    ("برفووووو خديجة", "Bravo Khadija", "bravo khadija"),
    ("ملا شخصية صبري تحفون برشا", "Quelle personnalité, Sabri, on l'adore", "malla chakhsiyya sabrii ta7foun barcha"),
    ("مبدعة و فنانة كبيرة...من أحسن الممثلات في تونس", "Créative et grande artiste... parmi les meilleures actrices de Tunisie", "moubdi3a w fannana kbira... men a7sen el momathlat fi tounes"),
    ("محلاها الدخلة يا امين ... الضحكة هي الكل", "Comme elle est belle avec sa voile, Amine... le sourire est tout", "ma7laha eddekhla ya amine... edh7ka hiya el kol"),
    ("برافوووووو سامى الفهري", "Bravo Sami Fehri", "bravo sami fehri"),
    ("وجيهة  مرأة ياسر طموحة", "Wajiha, femme de Yasser, ambitieuse", "wajiha mraa yasser tamousiha"),
    ("ما شاء الله عليها منورة", "Que Dieu la protège, elle rayonne", "ma cha allah 3liha manwara"),
    ("زايد ولد النهضة برافو ;)", "Zayed, fils de la renaissance, bravo", "zayed weld ennahda bravo"),
    ("فين تحطها تقد روحها", "Où que tu la mettes, elle se débrouille", "fin te7taha te9der rouhha"),
    ("الله العظيم طلع راجل", "Dieu est grand, il s'est révélé un homme", "allah el 3adhim tala3 rajel"),
    ("ربي ايوافقكوم", "Que Dieu vous aide", "rabi ywaf9kom"),
    ("هذا الانسان رااااقي جدا", "C'est une personne très raffinée", "hada el ensan raaaqi jiddan"),
    ("هذا بنت بلادي الف مبروك", "C'est la fille de mon pays, toutes mes félicitations", "hada bent bladi elf mabrouk"),
    ("برافو عليك بدر", "Bravo à toi Badr", "bravo 3lik bader"),
    ("فوزى رجل فى قمة الادب والتواضع وربى معاه", "Fawzi, un homme au sommet de la politesse et de l'humilité", "fawzi rajel fi 9met el adab w ettawado3 w rabi m3ah"),
    ("ربي يقويها نشالله و الحمد لله", "Que Dieu la renforce, si Dieu le veut, et louange à Dieu", "rabi ykawwiha nchallah w elhamdoulillah"),
    ("ممثلة موهوبة :)", "Une actrice talentueuse", "momathla mawhouba"),
    ("يضحك برشا. نحبو", "Ça fait beaucoup rire. On aime", "yedh7ek barcha. nen7bou"),
    ("روعة ولاه محلاحة حلقة الليلة", "Magnifique, par Dieu, quel bel épisode ce soir", "raw3a wallah ma7la7a 7el9a ellila"),
    ("راجل مورو قليل وجودو", "Un homme comme lui est rare", "rajel mawrou 9lil wjou9ou"),
    ("بالتوفيق والنجاح", "Bonne chance et réussite", "bettawfi9 w ennajah"),
    ("ماشالله عليها", "Que Dieu la protège", "machallah 3liha"),
    ("من أروع البرامج", "Parmi les programmes les plus formidables", "men arou3 el baramej"),
    ("الأخت محرزية سياسية راقية في الفكر و التفكير", "La sœur Maherzia, une politicienne raffinée dans sa pensée", "el okht maherzia siyasiya rakia fi el fikr w ettafkir"),
    ("ممثلة ممتازة و صاحبة قيم عالية", "Une excellente actrice avec de hautes valeurs", "momathla momtaza w sa7bet 9iyam 3alya"),
    ("برفوا وليد عرفت اش تحكي عجبتني", "Bravo Walid, tu as su quoi dire, ça m'a plu", "bravo walid 3raft ech tahki 3jebtni"),
    ("تحية تقدير واحترام إلى هدا الرجل", "Un hommage d'estime et de respect à cet homme", "ta7iya ta9dir w e7tiram ila hada el rajel"),
    ("نحترمو و نقدرو", "On le respecte et on l'estime", "ne7termou w ne9derou"),
    ("ربي يوفقق ياعلاء", "Que Dieu te réussisse, Ya Ala", "rabi ywaf9ek ya 3ala"),
    ("انسان طيب وعلى اخلاق عالية بارك الله فيه", "Une bonne personne avec une grande morale, que Dieu le bénisse", "ensan tayeb w 3la akhla9 3alya barek allah fih"),
    ("معلم وحدك وحدك.", "Maître, tu es incomparable", "mo3allem wa7dek wa7dek"),
    ("وهرا وزين تالحصيلو ربي يهنيك ويخليلك المدام", "Quelle beauté, quelle allure, que Dieu te réjouisse et garde ta femme", "wahra w zin tel7assilou rabi yhannik w ykhellilek el madam"),
    ("انسان ضامر ومتربي برافو", "Une personne humble et bien élevée, bravo", "ensan damer w mtarbi bravo"),
    ("تباركله عليها", "Que Dieu la bénisse", "tbarakle 3liha"),
    ("ربي يجازيكم", "Que Dieu vous récompense", "rabi yjazikom"),
    ("ما شاء الله", "Que Dieu le veuille", "ma cha allah"),
]

# ----------------------------------------------------------------------
# 3. Triplets construits à partir de TUNIZI
#    (darija_arabizi = phrase réelle de TUNIZI)
# ----------------------------------------------------------------------
triplets_tunizi = [
    ("man eheb rasoule mohamed", "Qui aime le prophète Mohamed", "من يحب الرسول محمد"),
    ("rabi yerhmou sofiane cha3ri", "Que Dieu ait pitié de Sofiane Chaâri", "الله يرحمه سفيان الشعري"),
    ("merci beaucoup salime", "Merci beaucoup Salime", "شكرا برشا سليم"),
    ("31 decembre 2019 n3amkom mabrouk nés lkoll", "31 décembre 2019, bonne année à tous", "31 ديسمبر 2019 عامكم مبروك للكل"),
    ("belehi noumrou l7al9a", "Quel est le numéro de l'épisode ?", "بليه نومرو الحلقة"),
    ("lwataniya lyoum be like", "La télé tunisienne aujourd'hui, c'est ça", "الوطنية اليوم بي كذا"),
    ("2004 de choufli hal une bonne partie", "En 2004, regarde Choufli Hal, c'était bien", "2004 شوفلي حل partie باهية"),
    ("qui aime choufli hal laik", "Qui aime Choufli Hal, likez", "اللي يحب شوفلي حل لايك"),
    ("qui love sbou3i allah yarhmou jem", "Qui aime Sboui, que Dieu ait son âme", "اللي يحب سبوعي الله يرحمه"),
    ("mezelna mad8anech lil 2020", "On n'est toujours pas entrés en 2020", "مازلنا ما دخلناش ل 2020"),
    ("rourou a3malouli abonner mela", "Rourou, abonne-toi", "رورو اعمللي أبوني"),
    ("men mestir inti", "Tu es une personne secrète", "مستير إنت"),
    ("chkoun y7eb sbou3i ya3mel abonne lel cont dyeli", "Qui aime Sboui doit s'abonner à ma chaîne", "شكون يحب سبوعي يعمل أبوني لقناتي"),
    ("yé 7asra", "Quel dommage", "يا حسرة"),
    ("alah yar7mou w ena3mou sbou3i", "Que Dieu ait son âme, Sboui", "الله يرحمه ويعزمه سبوعي"),
    ("hot jaime ida thaib sboui", "Mets un j'aime si tu aimes Sboui", "حط لايك إذا تحب سبوعي"),
    ("allah yarahmik ya sboui", "Que Dieu ait ton âme, Sboui", "الله يرحمك يا سبوعي"),
    ("wlh a7la mosalsel", "Par Dieu, le meilleur feuilleton", "والله أحلى مسلسل"),
    ("allah yarahmek yalkhoooo", "Que Dieu ait pitié de toi, mon cher", "الله يرحمك"),
    ("ili y7b choufli 7al ya3mel j aime", "Qui aime Choufli Hal met un j'aime", "اللي يحب شوفلي حل يعمل لايك"),
    ("a7la mousalsel", "Le meilleur feuilleton", "أحلى مسلسل"),
    ("tfarajt 3liih foukk 5 marattt", "Je l'ai vu plus de 5 fois", "تفرجت فيه فوق 5 مرات"),
    ("taw mech el tigani ga y3adi 3an sliman", "C'est pas encore le Tijani qui passe après Slimane", "تو مش التيجاني يعدي على سليمان"),
    ("ili yheb choufli hal ydayer jem", "Qui aime Choufli Hal fait un j'aime", "اللي يحب شوفلي حل داير لايك"),
    ("alahi yar7mek ya sofien eche3ri", "Que Dieu ait pitié de toi, Sofiane Eche3ri", "الله يرحمك يا سفيان الشعري"),
    ("allah yarhemk a sbou3i", "Que Dieu te prenne en pitié, Sboui", "الله يرحمك يا سبوعي"),
    ("allah yar7mk y sofyan cha3ri", "Que Dieu ait pitié de toi, Sofiane Chaâri", "الله يرحمك يا سفيان الشعري"),
    ("allh y a rhmek", "Que Dieu te pardonne", "الله يرحمك"),
    ("rabi yar7mek y r7mek", "Que Dieu ait pitié de toi, vraiment", "ربي يرحمك"),
    ("chkoun ytfrg aout 2019", "Qui a regardé la finale de 2019 ?", "شكون تفرج في أوت 2019"),
    ("rabi yarhmek ya sbou3i", "Que Dieu ait pitié de toi, Sboui", "ربي يرحمك يا سبوعي"),
    ("alah yar7mek ya sbou3i", "Que Dieu ait pitié de Sboui", "الله يرحمك يا سبوعي"),
    ("allah yarhmou", "Que Dieu ait son âme", "الله يرحمه"),
    ("allah yarmik ya sboui et kadiga", "Que Dieu ait ton âme, Sboui et Khadija", "الله يرحمك يا سبوعي وخديجة"),
    ("bravo toooooooooooooop", "Bravo, trop bien", "برافو روعة"),
    ("mahleha lamma", "Comme elle est belle, Lamma", "محلاها لمى"),
    ("nitfarig 3lih min lzaz", "Je le regarde par la fenêtre", "نتفرج فيه من الشباك"),
    ("ana toujour netfarege fih", "Je le regarde toujours", "أنا ديما نتفرج فيه"),
    ("the best of the best rabi yhrmek sab3oun", "Le meilleur du meilleur, que Dieu ait pitié de toi Sboui", "الأحسن من الأحسن ربي يرحمك سبوعي"),
    ("rabi yarhmou sab3oun ahsene momatel tounsi", "Que Dieu ait son âme, Sboui, le meilleur acteur tunisien", "ربى يرحمه سبوعي أحسن ممثل تونسي"),
    ("sab3oun ya katcout alla yarhmek", "Sboui, quel chat, que Dieu ait pitié de toi", "سبوعي يا قطوس الله يرحمك"),
    ("allah yarhmek ya sab3oun", "Que Dieu ait pitié de toi, Sbououn", "الله يرحمك يا سبوعي"),
    ("tbarkallah 3la zaineb", "Que Dieu bénisse Zaineb", "تبارك الله على زينب"),
    ("à la yarhmik", "Que Dieu ait pitié de toi aussi", "الله يرحمك"),
    ("chkoun 9a3ed ytfrj fi e5r nhar ta3 2019", "Qui regarde le dernier jour de 2019 ?", "شكون قاعد يتفرج في آخر نهار متاع 2019"),
    ("2020 winkom hhh", "2020, bonne année à vous haha", "2020 عامكم مبروك ههه"),
    ("2020 ya3ml lik hh", "En 2020 il te le fait haha", "2020 يعمل لك هه"),
    ("chkoun bch yetfarej 3lih ghodwaa hhhhh", "Qui va le regarder demain haha", "شكون باش يتفرج فيه غدا ههه"),
    ("ech3on yetfaraj fi 2020", "Qui regarde les programmes de 2020 ?", "شكون يتفرج في برامج 2020"),
]

# ----------------------------------------------------------------------
# 4. Vérification simple et écriture
# ----------------------------------------------------------------------
lignes = []
for arabe, francais, arabizi in triplets_tsac:
    # On vérifie que la phrase arabe vient bien de TSAC.
    if arabe not in tsac_phrases:
        raise ValueError(f"Phrase TSAC introuvable : {arabe}")
    lignes.append(
        {
            "french": francais,
            "darija_arabic": arabe,
            "darija_arabizi": arabizi,
        }
    )

for arabizi, francais, arabe in triplets_tunizi:
    # On vérifie que la phrase arabizi vient bien de TUNIZI.
    if arabizi not in tunizi_phrases:
        raise ValueError(f"Phrase TUNIZI introuvable : {arabizi}")
    lignes.append(
        {
            "french": francais,
            "darija_arabic": arabe,
            "darija_arabizi": arabizi,
        }
    )

colonnes = ["french", "darija_arabic", "darija_arabizi"]
chemin_csv = OUT_DIR / "comparison.csv"
with open(chemin_csv, "w", encoding="utf-8-sig", newline="") as f:
    ecrivain = csv.DictWriter(f, fieldnames=colonnes)
    ecrivain.writeheader()
    ecrivain.writerows(lignes)

print(f"Fichier créé : {chemin_csv}")
print(f"Nombre de triplets : {len(lignes)}")
print("ATTENTION : les traductions manuelles ne sont pas vérifiées par un locuteur natif.")
