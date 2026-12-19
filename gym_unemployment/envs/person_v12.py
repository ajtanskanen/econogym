'''
Henkilön tila v12-ympäristössä (päähenkilö tai puoliso).

step() purkaa tilavektorin kahdeksi Person-olioksi (m = päähenkilö, s = puoliso) ja koodaa ne takaisin
askeleen lopussa. Tilavektorin muoto ei muutu (ks. state_v12.state_encode/state_decode).

Tilahistoria (työssäoloehto, päivärahojen perusteet, 5 v keskiansio) ei ole tilavektorissa, vaan
ympäristön Infostate_v12-oliossa, joka säilyy askelten yli. Person.hist viittaa henkilön
PersonHistory-olioon; step asettaa sen purkamisen jälkeen.

slots=True: tuntemattoman attribuutin asettaminen kaatuu heti (AttributeError), joten kirjoitusvirhe
kentän nimessä ei luo hiljaa uutta muuttujaa.
'''
from dataclasses import dataclass, fields
from typing import Optional
from . infostate_v12 import PersonHistory


@dataclass(slots=True)
class Person:
    is_spouse: bool = False

    # tila ja ryhmä
    empstate: int = 0
    g: int = 0
    tis: float = 0.0                         # time in state
    old_empstate: int = 0                    # tila askeleen alussa

    # palkat
    wage: float = 0.0                        # tämän askeleen raakapalkka (= edellisen askeleen next_wage)
    old_wage: float = 0.0
    next_wage: float = 0.0
    paid_wage: float = 0.0
    old_paid_wage: float = 0.0
    pt_action: int = 0                       # tuntivalinta
    tyosuhde: bool = False                   # työsuhde (1) vai ei (0); vapailla (5,6,7,14) säilyy edeltävästä tilasta
    asumisaika: float = 0.0                  # Suomessa asuttu aika 16 ikävuoden jälkeen (v); kasvaa, kun ei ulkomailla eikä kuollut
    ulkomaalaistausta: bool = False          # ulkomaalaistaustainen (True) vai suomalaistaustainen (False); ei muutu episodin aikana
    pt_factor: float = 0.0
    wage_reduction: float = 0.0
    humancapital: float = 0.0

    # eläkkeet
    pension: float = 0.0                     # karttunut eläke
    tyoelake_maksussa: float = 0.0
    kansanelake: float = 0.0
    paid_pension: float = 0.0
    ove_paid: bool = False
    unemp_after_ra: float = 0.0

    # työttömyysturva
    pinkslip: bool = False
    toe: float = 0.0
    toekesto: float = 0.0
    toe58: bool = False
    tyoura: float = 0.0
    used_unemp_benefit: float = 0.0
    unempwage: float = 0.0
    unempwage_basis: float = 0.0
    alkanut_ansiosidonnainen: bool = False
    karenssia_jaljella: float = 0.0
    pvr_jaljella: float = 0.0
    basis_wage: float = 0.0

    # ajastimet
    life_left: float = 0.0
    until_disab: float = 0.0
    until_student: float = 0.0
    until_outsider: float = 0.0

    # preferenssi
    prefnoise: float = 0.0

    # askeleen sisäiset liput
    moved: bool = False                      # pakotettu siirtymä tehty tällä askeleella
    eroamiskarenssi: bool = False            # työstä eroamisen karenssi alkoi tällä askeleella (ei tilavektorissa)

    # tilahistoria (ei tilavektorissa; viittaus ympäristön Infostate_v12-olioon)
    hist: Optional[PersonHistory] = None

    def as_dict(self) -> dict:
        '''
        Henkilön kentät sanakirjana (ilman historiaviittausta).
        '''
        return {f.name: getattr(self,f.name) for f in fields(self) if f.name != 'hist'}
