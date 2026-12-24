'''
v12-mallin siirtymäintensiteetit Tilastokeskuksen poikkileikkausdatasta.

Python-toteutus työkirjojen "v12 tk intensiteetit {miehet|naiset} {vuosi}.xlsx" malleista
  - tkmalli3            työkyvyttömyyden alkavuus                   -> 'tk in'
  - outsidermalli       työvoiman ulkopuolelle ja sieltä pois       -> 'outsider in', 'outsider out'
  - armyopiskelija v2   opiskelijaksi/varusmieheksi ja sieltä pois  -> 'opiskelija in', 'opiskelija out'
  - syntyneet           syntyvyys äidin iän mukaan                  -> 'syntyneet in'
Lähtödata luetaan tiedostosta intensiteettidata.xlsx (välilehti "VUOSI SUKUPUOLI" ja parametrit), jonka
kokoa_intensiteettidata.py tekee työkirjoista.

Logiikka on vuoden 2025 työkirjojen mukainen (v12): opiskelijaksi siirtyvien pohjaan kuuluvat myös työvoiman
ulkopuoliset. Vanhempien vuosien työkirjoissa on vuosikohtaisia poikkeamia, joita ei toisteta.

Intensiteetit ovat vuosittaisia ikävuosille 18-70 (53 arvoa), kuten rates.py:n taulukoissa.
Poikkileikkauksen osuuksien muutos iän mukaan tulkitaan kohortin muutokseksi (vakaa tila):
osuuden kasvu on sisäänvirtaa ja lasku ulosvirtaa. Lisäksi kumpaankin suuntaan lisätään peruslisävirta, ja
ulosvirrasta vähennetään muihin tiloihin (tk, vanhempainvapaa, työvoiman ulkopuoli) suoraan siirtyvät.

Opiskelijat (oletus, mallin_poistumat, 10.12.2026):
  - intensiteetit lasketaan koulutusryhmittäin (rates.group_weights: 0 perus/toinen aste, 1 ISCED 4-6,
    2 ISCED 7-8) työkirjan miehet 2025 välilehden "armyopiskelija v3" ryhmätavoitteista: varusmiehet jakautuvat
    ryhmille väestöosuuksien mukaan, siviiliopiskelijoista RYHMAJAKO (0,4 ja 0,6) ryhmille 1 ja 2 enintään
    RYHMAKATTO (0,9) ryhmän väestöstä, loput ryhmään 0. Sisäänvirran pohja jaetaan ryhmille ei-opiskelijoiden
    osuuksien mukaan. Sama sääntö naisille (naisten työkirjassa ei ole v3-välilehteä).
  - ulosvirrasta vähennetään mallin mitatut muut poistumat (välilehti mallin_poistumat, mallin_poistumat.py)
    kilpailevana riskinä Excelin vähennyksen sijaan
  - virrat sovitetaan niin, että mallin ikävuosikeskiarvot vastaavat ryhmätavoitteita (sovita_opiskelijavirrat,
    23.12.2026), ja sisäänvirrasta vähennetään ulkomailta suoraan opiskelijoiksi saapuvat (mallin_saapuvat_opisk)
  - virrat ovat osuuksien muutoksia vuoden lopun ikävuodesta a ikävuoteen a+1 eli tapahtuvat tarkoissa iissä
    a+0,5...a+1,5; malli siirtää ne puoli vuotta myöhemmäksi (rates.scale_rates, shift_half; opiskelijat ja
    outsiderit), esim. kevään valmistumiset (ikä noin 18,4-19,4) jakautuvat ikävuosille 18 ja 19. Ryhmän
    opiskelijaosuus 18,0-vuotiaana ('opiskelija 18.0 osuus ryhmä', rates.get_student_share18_v12) sovitetaan neljännesvuosittaisella kohorttiketjulla niin, että osuuden keskiarvo
    ikävuonna 18 vastaa ryhmän tavoitetta
  - työvoiman ulkopuolisten ulosvirrasta vähennetään vastaavasti mallin mitatut muut poistumat (sarakkeet
    {sukupuoli}_outsider) kilpailevana riskinä tk- ja vanhempainvapaavähennyksen sijaan
  - mallin_poistumat mitataan simuloinnista, joten intensiteetit päivitetään iteroiden: simuloi, mittaa
    (mallin_poistumat.py), laske intensiteetit uudelleen

Käyttö:
    from intensiteetit_v12 import Intensiteetit, paivita_muut_data
    paivita_muut_data(2025, 'muut2025.csv')  # vanhempainvapaa- ja sv-osuudet simuloinnista (get_muut) dataan
    I = Intensiteetit()                      # oletuksena intensiteettidata.xlsx tämän tiedoston hakemistosta
    res = I.laske(2025, 'miehet')            # dict: 'opiskelija in', 'opiskelija out', 'outsider in', ...
    I.tulosta_rates(2025)                    # yhden vuoden taulukot
    I.rates_koodi([2018, ..., 2026])         # rates.py:n if/elif-lohkot kaikille vuosille (konversio_v12.ipynb)

Komentoriviltä: python intensiteetit_v12.py [vuosi]
'''
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

DATAFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intensiteettidata.xlsx')
MIN_AGE, MAX_AGE = 18, 70
N_AGES = MAX_AGE - MIN_AGE + 1       # 53; Excel-rivit 5..57
BIRTH_MAX_AGE = 54                   # syntyneet-välilehti: äidin ikä 18-54
FLOW_MAX_AGE = 67                    # outsider-/opiskelijamallin virtasarakkeet Excel-riveillä 5..54 (ikä 18-67)

TK_MIN = 0.0003                      # tkmalli3!F: alkavuuden alaraja (osuutena)
OUTSIDER_LISAVIRTA = 0.2             # outsidermalli!S: peruslisävirta ulos (enintään)
OUTSIDER_TYHJA = 1e-6                # outsidermalli!S: tätä pienempi osuus -> lisävirta 1
RYHMAJAKO = (0.4, 0.6)               # armyopiskelija v3: siviiliopiskelijoista ryhmille 1 ja 2
RYHMAKATTO = 0.9                     # armyopiskelija v3: ryhmän opiskelijaosuus enintään
RYHMA_SISAAN_MAX = 0.5               # ryhmän peruslisävirran sisäänvirta enintään (pieni pohja, osuus lähellä kattoa)
RYHMA_ULOS_MAX = 0.95                # ryhmän kokonaispoistuma enintään vuodessa
SOVITUS_KERRAT, SOVITUS_ASKEL = 5, 0.7  # opiskelijavirtojen sovitus ikävuosikeskiarvoihin (sovita_opiskelijavirrat)
RYHMA_OSUUS_MIN = 0.005              # tätä pienemmällä ryhmän osuudella ulosvirta = sukupuolen ulosvirta


# muut-csv:n sarakkeet (get_muut) -> intensiteettidata.xlsx:n sarakkeet
MUUT_SARAKKEET = {'kht_osuus': 'vv_ulkopuolella', 'vv_osuus': 'vv_tyovoimassa', 'sv_osuus': 'sv_tyovoimassa'}
SUKUPUOLI_PAATE = {'miehet': 'm', 'naiset': 'n'}
RATES_LOHKOT = ((('outsider in', 'outsider out'), ('_in', '_out')),
                (('tk in',), ('_in',)),
                (('syntyneet in',), ('_in',)))


def lue_muut_csv(csvfile: str) -> pd.DataFrame:
    '''episodestats.get_muut(csv=...)-tiedosto: ';'-erotin, desimaalipilkku, indeksinä ikä.'''
    df = pd.read_csv(csvfile, sep=';', decimal=',', header=0, index_col=0).fillna(0)
    df.index = np.round(df.index.astype(float)).astype(int)
    return df


def paivita_muut_data(vuosi: int, csvfile: str, datafile: str = DATAFILE) -> None:
    '''
    Kopioi muut-csv:n vanhempainvapaa- ja sairauspäivärahaosuudet (ikä 18-70) intensiteettidata.xlsx:n välilehdille
    "VUOSI miehet" ja "VUOSI naiset". Korvaa työkirjojen muut data -välilehden päivityksen ja tallennuksen Excelissä.
    '''
    df = lue_muut_csv(csvfile)
    wb = openpyxl.load_workbook(datafile)
    for sukupuoli, paate in SUKUPUOLI_PAATE.items():
        ws = wb[f'{vuosi} {sukupuoli}']
        otsikot = {c.value: c.column for c in ws[1]}
        for r in range(2, ws.max_row + 1):
            ika = ws.cell(r, otsikot['ikä']).value
            for kohde, lahde in MUUT_SARAKKEET.items():
                arvo = df.at[ika, f'{lahde}_{paate}'] if ika in df.index else 0.0
                ws.cell(r, otsikot[kohde]).value = float(arvo)
    wb.save(datafile)


class Intensiteetit:
    def __init__(self, datafile: str = DATAFILE, ulkopuoliset_opiskelijoiksi: bool = True,
                 mallin_poistumat: bool = True):
        '''
        ulkopuoliset_opiskelijoiksi: opiskelijaksi siirtyvien pohjaan kuuluvat myös työvoiman ulkopuoliset
        (v12, työkirjat 2025). False = vuosien 2018-2024 ja 2026 työkirjojen tapa (vain muut kuin ulkopuoliset).
        mallin_poistumat: opiskelijoiden ja työvoiman ulkopuolisten ulosvirrasta vähennetään mallin muut poistumat
        (välilehti mallin_poistumat, mallin_poistumat.py) kilpailevana riskinä Excelin tk-, vanhempainvapaa- ja
        outsider-vähennyksen sijaan, jolloin mallin kokonaispoistuma vastaa havaittua. False = Excelin tapa.
        '''
        self.datafile = datafile
        self.ulkopuoliset_opiskelijoiksi = ulkopuoliset_opiskelijoiksi
        self.parametrit = pd.read_excel(datafile, sheet_name='parametrit')
        self.muut_poistumat = None
        self.outsider_poistumat = {}
        if mallin_poistumat:
            mp = pd.read_excel(datafile, sheet_name='mallin_poistumat')
            assert list(mp['ikä']) == list(range(MIN_AGE, MAX_AGE + 1))
            self.muut_poistumat = {s: mp[s].to_numpy(float) for s in ('miehet', 'naiset')}
            self.outsider_poistumat = {s: mp[f'{s}_outsider'].to_numpy(float) for s in ('miehet', 'naiset')
                                       if f'{s}_outsider' in mp}
        # ulkomailta suoraan työvoiman ulkopuolelle saapuvat (mallin_poistumat.arvioi_saapuvat)
        self.saapuvat = None
        if mallin_poistumat and 'mallin_saapuvat' in pd.ExcelFile(datafile).sheet_names:
            self.saapuvat = pd.read_excel(datafile, sheet_name='mallin_saapuvat')
        # ulkomailta suoraan opiskelijoiksi saapuvat koulutusryhmittäin (mallin_poistumat.arvioi_saapuvat_opiskelijat)
        self.saapuvat_opisk = None
        if mallin_poistumat and 'mallin_saapuvat_opisk' in pd.ExcelFile(datafile).sheet_names:
            self.saapuvat_opisk = pd.read_excel(datafile, sheet_name='mallin_saapuvat_opisk')

    def lue(self, vuosi: int, sukupuoli: str) -> pd.DataFrame:
        df = pd.read_excel(self.datafile, sheet_name=f'{vuosi} {sukupuoli}')
        df = df[df['ikä'].notna()].reset_index(drop=True)  # välilehdellä voi olla ikää 70 vanhempien rivejä ilman ikää
        assert list(df['ikä']) == list(range(MIN_AGE, MAX_AGE + 1)), 'ikärivit 18-70 puuttuvat'
        return df

    def parametri(self, vuosi: int, sukupuoli: str, nimi: str) -> float:
        p = self.parametrit
        rivi = p[(p['vuosi'] == vuosi) & (p['sukupuoli'] == sukupuoli)]
        assert len(rivi) == 1, (vuosi, sukupuoli)
        return float(rivi[nimi].iloc[0])

    @staticmethod
    def ryhmapainot(vuosi: int) -> np.ndarray:
        '''Koulutusryhmien väestöosuudet (miehet, naiset) x 3 kuten mallissa (rates.Rates.group_weights).'''
        from gym_unemployment.envs.rates import Rates
        return np.array(Rates(year=vuosi, silent=True).group_weights, dtype=float)

    @staticmethod
    def osuudet(df: pd.DataFrame) -> dict:
        '''Yhteensä-välilehti: tilojen osuudet väestöstä.'''
        pop = df['väestö'].to_numpy(float)
        o = {k: df[k].to_numpy(float) / pop for k in
             ('työlliset', 'työttömät', 'opiskelijat', 'varusmiehet', 'eläkeläiset', 'muut_ulkopuolella',
              'työkyvyttömät', 'työvoiman_ulkopuolella')}
        o['kht'] = df['kht_osuus'].to_numpy(float)
        o['vv'] = df['vv_osuus'].to_numpy(float)
        o['sv'] = df['sv_osuus'].to_numpy(float)
        # työvoimassa olevat ilman vanhempainvapaita, kotihoidontukea ja sairauspäivärahaa
        o['muut'] = (1 - o['työvoiman_ulkopuolella']) - o['sv'] - o['vv'] - o['kht']
        o['tk'] = np.minimum(o['työkyvyttömät'], o['eläkeläiset'])
        return o

    @staticmethod
    def tkmalli3(o: dict, kerroin: float, sukupuoli: str) -> np.ndarray:
        '''
        Työkyvyttömyyden alkavuus: tk-osuuden kasvu iän mukaan (kolmen vuoden liukuva keskiarvo) suhteessa
        riskiväestöön, kerrottuna kalibrointikertoimella. Riskiväestö on väestö ilman työkyvyttömiä, muita eläkeläisiä
        ja sairauspäivärahalla olevia (uusi alkavuus ei koske heitä). Työkyvyttömät ovat pääosin eläkeläisiä, joten
        heidät vähennetään vain kerran; tkmalli3 vähensi heidät työllisten, työttömien, opiskelijoiden ja
        ulkopuolisten summasta, jossa eläkeläisiä ei ole (korjattu 22.12.2026). Ikävuodesta 61 (Excel-rivi 48) eteenpäin alkavuus
        ekstrapoloidaan neljän vuoden keskimääräisillä muutoksilla.
        '''
        n = N_AGES
        C = o['tk']
        E = np.append(C[1:], 0.0) - C                                # viimeisen jälkeen tyhjä solu = 0
        H = 1.0 - np.maximum(o['työkyvyttömät'], o['eläkeläiset']) - o['sv']
        F = np.zeros(n)
        F[0] = E[0] / H[0]
        for i in range(1, n):
            F[i] = max(TK_MIN, np.mean(E[i - 1:i + 2]) / H[i])       # AVERAGE ohittaa tyhjät (i = n-1)
        k_ex = 43                                                    # Excel-rivi 48, ikä 61
        J, M, N, O, P = (np.zeros(n) for _ in range(5))
        for i in range(n):
            if i < k_ex:
                J[i] = F[i] * kerroin
            else:
                P[i] = N[k_ex - 1] + J[k_ex - 1] if i == k_ex else P[i - 1] + N[i - 1]
                J[i] = P[i]
            M[i] = E[0] if i == 0 else J[i] - J[i - 1]
            if 4 <= i < k_ex:
                N[i] = np.mean(M[i - 3:i + 1])
                if i >= 5:
                    O[i] = N[i] - N[i - 1]
            elif i >= k_ex:
                if sukupuoli == 'miehet':
                    N[i] = max(N[i - 1], np.mean(M[i - 3:i + 1]))
                else:
                    N[i] = np.mean(M[i - 3:i + 1]) if i == k_ex else N[i - 1] + O[i - 1]
                O[i] = max(O[i - 1], N[i] - N[i - 1])
        return J

    @staticmethod
    def syntyneet(naiset: pd.DataFrame) -> np.ndarray:
        '''Syntyvyys: elävänä syntyneet / (naiset - työkyvyttömät naiset) äidin iän mukaan (ikä 18-54, muuten 0).
        Syntyneet ja nimittäjä luetaan saman vuoden naiset-välilehdeltä myös miesten intensiteeteissä
        (miesten välilehdillä ei ole syntyneitä).'''
        F = np.zeros(N_AGES)
        k = BIRTH_MAX_AGE - MIN_AGE + 1
        nimittaja = naiset['väestö'].to_numpy(float)[:k] - naiset['työkyvyttömät'].to_numpy(float)[:k]
        F[:k] = naiset['syntyneet'].to_numpy(float)[:k] / nimittaja
        return F

    @staticmethod
    def outsidermalli(o: dict, opisk: np.ndarray, tk: np.ndarray, vanhvapaa: np.ndarray,
                      muu_poistuma: np.ndarray = None, saapuvat: np.ndarray = None):
        '''
        Työvoiman ulkopuoliset (ilman kotihoidontukea). Osuuden kasvu on sisäänvirtaa muista ja opiskelijoista,
        lasku ulosvirtaa. Lisäksi peruslisävirta (enintään 0,2) molempiin suuntiin; ulosvirrasta vähennetään
        tk:lle ja vanhempainvapaalle siirtyvät (Excel) tai mallin mitatut muut poistumat (muu_poistuma,
        kilpailevana riskinä, mallin_poistumat.py). Palauttaa (sisään, ulos).

        Sisäänvirran riskiväestö L: opiskelijat, varusmiehet ja työvoima ilman sairauspäivärahalla ja vanhempainvapaalla
        olevia sekä kotihoidontuella olevat, joiden outsider-ajastin kuluu tuen aikana ja laukeaa tuen päätyttyä
        (korjattu 22.12.2026: kotihoidontuki vähennettiin työvoimasta, johon se ei kuulu). Sisäänvirta muunnetaan
        niin, että neljännesvuosittaiset virrat tuottavat vuosittaisen osuuden muutoksen (neljannesvuosi_sisaan).

        saapuvat: ulkomailta suoraan työvoiman ulkopuolelle saapuvien vaikutus osuuteen vuodessa mallin iän mukaan;
        vähennetään tarvittavasta sisäänvirrasta (datan muutos a -> a+1 tapahtuu iissä a+0,5...a+1,5).
        '''
        n = N_AGES
        G = np.maximum(0.0, o['muut_ulkopuolella'] - o['kht'])
        kf = FLOW_MAX_AGE - MIN_AGE + 1
        H = np.zeros(n)
        H[:kf] = G[1:kf + 1] - G[:kf]
        L = opisk + (1 - o['työvoiman_ulkopuolella']) - o['sv'] - o['vv'] + o['kht']
        with np.errstate(divide='ignore', invalid='ignore'):
            Nu = np.where(H < 0, -H / G, 0.0)
            Os = np.where(H > 0, H / L, 0.0)
            S = np.where(G < OUTSIDER_TYHJA, 1.0, np.minimum(OUTSIDER_LISAVIRTA, 1 - Nu))
            T = S * G / L
        Q = np.zeros(n)
        Q[:kf] = vanhvapaa[:kf]
        if muu_poistuma is None:
            ulos = np.maximum(Nu + S - tk - Q, 0.0)
        else:
            ulos = Intensiteetit.ulosvirta(Nu + S, muu_poistuma)
        poistuma = ulos if muu_poistuma is None else 1 - (1 - ulos) * (1 - muu_poistuma)
        sisaan = T + Os
        if saapuvat is not None:
            sisaan = np.maximum(0.0, sisaan - 0.5 * (saapuvat + np.append(saapuvat[1:], saapuvat[-1])) / L)
        sisaan = Intensiteetit.neljannesvuosi_sisaan(sisaan, poistuma)
        return sisaan, ulos

    @staticmethod
    def neljannesvuosi_sisaan(sisaan: np.ndarray, poistuma: np.ndarray, timestep: float = 0.25) -> np.ndarray:
        '''
        Vuosittainen sisäänvirta, joka neljännesvuosittain toteutettuna tuottaa halutun osuuden vuoden lopussa.
        Osa vuoden aikana tulleista ehtii poistua ennen vuoden loppua: neljännesvuosivirrasta i jää vuoden lopussa
        jäljelle i*poistuma/e, missä e = 1-(1-poistuma)^timestep. Siksi i = sisaan*e/poistuma (ilman poistumaa
        sisaan*timestep), ja palautetaan vastaava vuosittainen todennäköisyys 1-(1-i)^(1/timestep).
        '''
        p = np.clip(np.asarray(poistuma, dtype=float), 0.0, 1.0)
        e = 1 - (1 - p) ** timestep
        k = np.where(p > 1e-9, e / np.maximum(p, 1e-9), timestep)
        return 1 - (1 - np.clip(sisaan * k, 0.0, 1.0)) ** (1 / timestep)

    @staticmethod
    def armyopiskelija(o: dict, lisavirta: np.ndarray, tk: np.ndarray, vanhvapaa: np.ndarray,
                       outsider_in: np.ndarray, ulkopuoliset: bool = True, muu_poistuma: np.ndarray = None):
        '''
        Opiskelijat ja varusmiehet. Osuuden lasku on ulosvirtaa, kasvu sisäänvirtaa muista ja työvoiman
        ulkopuolisista. Lisäksi peruslisävirta ulos ja vastaava sisäänvirta; ulosvirrasta vähennetään suoraan
        vanhempainvapaalle, työvoiman ulkopuolelle ja tk:lle siirtyvät (Excel) tai mallin mitatut muut poistumat
        (muu_poistuma, kilpailevana riskinä). Palauttaa (sisään, ulos, apu), apu: osuus F, pohja I ja
        kokonaispoistuma M+T.

        Kun muu_poistuma on annettu (v12), pohjaan luetaan myös kotihoidontuella olevat, joiden opiskeluajastin kuluu
        tuen aikana, ja sisäänvirta muunnetaan neljännesvuosittaiseksi (neljannesvuosi_sisaan) (korjattu 23.12.2026).
        '''
        n = N_AGES
        kf = FLOW_MAX_AGE - MIN_AGE + 1
        F = o['opiskelijat'] + o['varusmiehet']
        I = o['muut'] + o['muut_ulkopuolella'] if ulkopuoliset else o['muut'].copy()  # v12: myös ulkopuoliset
        if muu_poistuma is not None:
            I = I + o['kht']  # muut (työvoima) ei sisällä kotihoidontukea, joka on vähennetty siitä turhaan
        K = np.append(F[1:], 0.0) - F
        with np.errstate(divide='ignore', invalid='ignore'):
            M = np.minimum(1.0, np.where(K < 0, -K / F, 0.0))
            N = np.where(K > 0, K / I, 0.0)
        N[kf:] = 0.0
        O, P, T = np.zeros(n), np.zeros(n), np.zeros(n)
        O[:kf], P[:kf] = vanhvapaa[:kf], outsider_in[:kf]
        T[:kf] = np.nan_to_num(lisavirta[:kf])
        with np.errstate(divide='ignore', invalid='ignore'):
            U = np.where(T > 0, T * F / I, 0.0)
        if muu_poistuma is None:  # Excel: vähennys suoraan
            ulos = np.maximum(0.0, M + T - (O + P + tk))
        else:
            ulos = Intensiteetit.ulosvirta(M + T, muu_poistuma)
        sisaan = U + N
        if muu_poistuma is not None:
            sisaan = Intensiteetit.neljannesvuosi_sisaan(sisaan, 1 - (1 - ulos) * (1 - muu_poistuma))
        return sisaan, ulos, {'F': F, 'I': I, 'kokonaispoistuma': M + T}

    @staticmethod
    def ulosvirta(kokonaispoistuma: np.ndarray, muu_poistuma: np.ndarray) -> np.ndarray:
        '''Mallissa ulosvirta ja muut poistumat ovat kilpailevia riskejä: 1-(1-ulos)(1-muu) = kokonaispoistuma.'''
        with np.errstate(divide='ignore', invalid='ignore'):
            ulos = np.where(muu_poistuma < 1.0,
                            1.0 - (1.0 - np.minimum(1.0, kokonaispoistuma)) / (1.0 - muu_poistuma), 0.0)
        return np.clip(ulos, 0.0, 1.0)

    @staticmethod
    def siirra(p: np.ndarray) -> np.ndarray:
        '''
        Vuosittaiset todennäköisyydet mallin ajoitukseen (rates.scale_rates, shift_half): virta G[a]->G[a+1] tapahtuu
        tarkoissa iissä a+0,5...a+1,5, joten ikävuonna a 1-sqrt((1-p[a-1])(1-p[a])) ja ikävuonna 18 1-sqrt(1-p18).
        '''
        q = 1 - np.clip(np.array(p, dtype=float), 0.0, 1.0)
        out = np.empty_like(q)
        out[0] = 1 - np.sqrt(q[0])
        out[1:] = 1 - np.sqrt(q[:-1] * q[1:])
        return out

    @classmethod
    def kohorttipolku(cls, S0: float, ulos: np.ndarray, muu: np.ndarray, sisaan: np.ndarray, pohja: np.ndarray,
                      timestep: float = 0.25, saapuvat: np.ndarray = None) -> np.ndarray:
        '''
        Opiskelijaosuuden keskiarvo kunkin ikävuoden aikana, kun osuus 18,0-vuotiaana on S0, opiskelusta poistutaan
        ulosvirtana (ulos) ja muihin tiloihin (muu, kilpaileva riski) ja sisään tullaan pohjasta (osuus pohja).
        Vuosittaiset todennäköisyydet toteutuvat neljännesvuosittain; ulos- ja sisäänvirta mallin ajoituksella
        (siirra, puoli vuotta myöhemmäksi). Muut poistumat on mitattu mallista mallin iillä, joten niitä ei siirretä.
        saapuvat: ulkomailta saapuvien vaikutus osuuteen vuodessa mallin iillä.
        '''
        n = int(round(1 / timestep))
        poistuma = 1 - (1 - cls.siirra(ulos)) * (1 - np.asarray(muu, dtype=float))
        sis = cls.siirra(sisaan)
        S, ka = S0, np.zeros(len(poistuma))
        for a in range(len(poistuma)):
            e = 1 - (1 - poistuma[a]) ** timestep
            i = (1 - (1 - sis[a]) ** timestep) * pohja[a] + (0.0 if saapuvat is None else saapuvat[a] * timestep)
            for _ in range(n):
                ka[a] += S / n
                S = S * (1 - e) + i
        return ka

    @staticmethod
    def ryhmaosuudet(o: dict, w: np.ndarray) -> np.ndarray:
        '''
        armyopiskelija v3: opiskelijoiden ja varusmiesten osuus kunkin koulutusryhmän väestöstä (3 x ikä).
        w: sukupuolen ryhmäosuudet (rates.group_weights). Varusmiehet jakautuvat väestöosuuksien mukaan,
        siviiliopiskelijoista RYHMAJAKO ryhmille 1 ja 2 (enintään RYHMAKATTO ryhmästä), loput ryhmään 0.
        '''
        D, E = o['opiskelijat'], o['varusmiehet']
        S = np.zeros((3, len(D)))
        for g, jako in ((1, RYHMAJAKO[0]), (2, RYHMAJAKO[1])):
            S[g] = np.minimum(RYHMAKATTO * w[g], w[g] * E + np.minimum(jako * D, jako * D / (w[1] + w[2])))
        S[0] = np.maximum(D + E - S[1] - S[2], 0.0)
        return S / np.asarray(w)[:, None]

    @staticmethod
    def opiskelijavirrat(F: np.ndarray, I: np.ndarray, lisavirta: np.ndarray, muu_poistuma: np.ndarray,
                         ulos_oletus: np.ndarray = None, saapuvat: np.ndarray = None):
        '''
        Ryhmän opiskelijoiden sisään- ja ulosvirta osuudesta F ja sisäänvirran pohjasta I (armyopiskelija v2
        -logiikka ilman Excelin vähennyksiä): osuuden lasku on poistumaa, kasvu sisäänvirtaa; peruslisävirta
        molempiin suuntiin, kuitenkin niin, että sen sisäänvirta on enintään RYHMA_SISAAN_MAX; kokonaispoistuma
        enintään RYHMA_ULOS_MAX; mallin muut poistumat vähennetään kilpailevana riskinä. Kun ryhmän osuus on alle
        RYHMA_OSUUS_MIN, ulosvirta on ulos_oletus (sukupuolen ulosvirta). Palauttaa (sisään, ulos).
        saapuvat: ulkomailta suoraan opiskelijoiksi saapuvien vaikutus ryhmän osuuteen vuodessa mallin iän mukaan;
        vähennetään sisäänvirrasta (datan muutos a -> a+1 tapahtuu iissä a+0,5...a+1,5). Sisäänvirta muunnetaan
        neljännesvuosittaiseksi (neljannesvuosi_sisaan).
        '''
        kf = FLOW_MAX_AGE - MIN_AGE + 1
        F = np.maximum(F, 0.0)
        K = np.append(F[1:], 0.0) - F
        T = np.zeros(len(F))
        T[:kf] = np.nan_to_num(lisavirta[:kf])
        with np.errstate(divide='ignore', invalid='ignore'):
            T = np.where(F > 0, np.minimum(T, RYHMA_SISAAN_MAX * I / F), T)
            M = np.minimum(1.0, np.where(K < 0, -K / F, 0.0))
            N = np.where(K > 0, K / I, 0.0)
            U = np.where((T > 0) & (I > 0), T * F / I, 0.0)
        N[kf:] = 0.0
        ulos = Intensiteetit.ulosvirta(np.minimum(np.nan_to_num(M) + T, RYHMA_ULOS_MAX), muu_poistuma)
        if ulos_oletus is not None:
            ulos = np.where(F < RYHMA_OSUUS_MIN, ulos_oletus, ulos)
        sisaan = np.nan_to_num(U + N)
        if saapuvat is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                s = np.nan_to_num(0.5 * (saapuvat + np.append(saapuvat[1:], saapuvat[-1])) / I, posinf=0.0, neginf=0.0)
            sisaan = np.where(sisaan > 0, np.maximum(0.0, sisaan - s), sisaan)
        return Intensiteetit.neljannesvuosi_sisaan(sisaan, 1 - (1 - ulos) * (1 - muu_poistuma)), ulos

    @classmethod
    def sovita_opiskelijavirrat(cls, F: np.ndarray, I: np.ndarray, lisavirta: np.ndarray, muu: np.ndarray,
                                ulos_oletus: np.ndarray, saapuvat: np.ndarray = None):
        '''
        Ryhmän sisään- ja ulosvirta sekä lisäys 18,0-vuotiaana niin, että mallin ikävuosikeskiarvot (kohorttipolku)
        vastaavat osuutta F. Datan osuus on ikävuoden keskiarvo ja virrat siirretään puoli vuotta (siirra), joten
        kertaluonteinen muutos (toisen asteen päättyminen 18-19-vuotiaana) näkyisi seuraavan ikävuoden keskiarvossa
        vain osittain ja 19-21-vuotiaita opiskelijoita olisi liikaa. Näennäistä osuuspolkua Fs korjataan
        SOVITUS_KERRAT kertaa polun virheellä; harva kierrosmäärä pitää virrat tasaisina. Palauttaa parhaan
        kierroksen (sisään, ulos, lisäys18).
        '''
        Fs, paras = F.copy(), None
        for _ in range(SOVITUS_KERRAT + 1):
            with np.errstate(divide='ignore', invalid='ignore'):
                Is = np.nan_to_num((1 - Fs) * I / (1 - F))
            sisaan, ulos = cls.opiskelijavirrat(Fs, Is, lisavirta, muu, ulos_oletus, saapuvat)
            d = cls.sovita_lisays18(F, ulos, muu, sisaan, I, saapuvat)
            ero = cls.kohorttipolku(F[0] + d, ulos, muu, sisaan, I, saapuvat=saapuvat) - F
            virhe = np.abs(ero[:FLOW_MAX_AGE - MIN_AGE + 1 - 6]).sum()
            if paras is None or virhe < paras[0]:
                paras = (virhe, sisaan, ulos, d)
            Fs = np.clip(Fs - SOVITUS_ASKEL * ero, 1e-4, 0.995)
            Fs[0] = F[0]
        return paras[1:]

    @classmethod
    def sovita_lisays18(cls, F: np.ndarray, ulos: np.ndarray, muu: np.ndarray, sisaan: np.ndarray,
                        pohja: np.ndarray, saapuvat: np.ndarray = None) -> float:
        '''
        Opiskelijaosuuden lisäys 18,0-vuotiaana, jolla kohorttipolun keskiarvo ikävuonna 18 vastaa havaittua F[0]
        (ulos- ja sisäänvirta sekä muut poistumat annettuina).
        '''
        from scipy.optimize import brentq
        ero = lambda d: cls.kohorttipolku(F[0] + d, ulos, muu, sisaan, pohja, saapuvat=saapuvat)[0] - F[0]
        a, b = -F[0], 1.0 - F[0]
        if ero(a) * ero(b) > 0:  # tavoitetta ei saavuteta: lähin raja
            return a if abs(ero(a)) < abs(ero(b)) else b
        return float(brentq(ero, a, b))

    def laske(self, vuosi: int, sukupuoli: str) -> dict:
        '''Intensiteetit-välilehti: vuosittaiset intensiteetit ikävuosille 18-70.'''
        df = self.lue(vuosi, sukupuoli)
        o = self.osuudet(df)
        tk = self.tkmalli3(o, self.parametri(vuosi, sukupuoli, 'tk_kerroin'), sukupuoli)
        synt = self.syntyneet(df if sukupuoli == 'naiset' else self.lue(vuosi, 'naiset'))
        if sukupuoli == 'miehet':
            vanhvapaa = synt * self.parametri(vuosi, sukupuoli, 'miesten_osallistumiskerroin')
        else:
            vanhvapaa = synt
        opisk = o['opiskelijat'] + o['varusmiehet']
        saap = None if self.saapuvat is None else self.saapuvat[f'{vuosi} {sukupuoli}'].to_numpy(float)
        out_in, out_out = self.outsidermalli(o, opisk, tk, vanhvapaa, self.outsider_poistumat.get(sukupuoli), saap)
        muu = None if self.muut_poistumat is None else self.muut_poistumat[sukupuoli]
        op_in, op_out, apu = self.armyopiskelija(o, df['opiskelu_lisävirta_ulos'].to_numpy(float), tk, vanhvapaa,
                                                 out_in, self.ulkopuoliset_opiskelijoiksi, muu)
        lisays18 = 0.0
        ryhma = {}
        if muu is not None:
            lisays18 = self.sovita_lisays18(apu['F'], op_out, muu, op_in, apu['I'])
            # koulutusryhmittäin (armyopiskelija v3)
            w = self.ryhmapainot(vuosi)[0 if sukupuoli == 'miehet' else 1]
            Fg = self.ryhmaosuudet(o, w)
            lisavirta = df['opiskelu_lisävirta_ulos'].to_numpy(float)
            ryhma = {'opiskelija in ryhmä': np.zeros((3, N_AGES)), 'opiskelija out ryhmä': np.zeros((3, N_AGES)),
                     'opiskelija osuus ryhmä': Fg, 'opiskelija 18.0 osuus ryhmä': np.zeros(3)}
            for g in range(3):
                sg = (None if self.saapuvat_opisk is None
                      else self.saapuvat_opisk[f'{vuosi} {sukupuoli} {g}'].to_numpy(float))
                with np.errstate(divide='ignore', invalid='ignore'):
                    Ig = np.nan_to_num((1 - Fg[g]) * apu['I'] / (1 - apu['F']))
                gi, go, d18 = self.sovita_opiskelijavirrat(Fg[g], Ig, lisavirta, muu, op_out, sg)
                ryhma['opiskelija in ryhmä'][g], ryhma['opiskelija out ryhmä'][g] = gi, go
                ryhma['opiskelija 18.0 osuus ryhmä'][g] = Fg[g][0] + d18
        return {**ryhma, 'ikä': np.arange(MIN_AGE, MAX_AGE + 1),
                'opiskelija in': op_in, 'opiskelija out': op_out,
                'outsider in': out_in, 'outsider out': out_out,
                'tk in': tk, 'syntyneet in': synt,
                'opiskelija 18.0 lisäys': lisays18}

    def rates_koodi(self, vuodet, desimaalit: int = 8) -> str:
        '''
        rates.py:n get_student_rate_v12-, get_outsider_rate_v12-, get_eff_disab_rate_v11-, get_birth_rate_v11- ja
        get_student_share18_v12-funktioiden if/elif-lohkot annetuille vuosille (kuten konversio_v12.ipynb:n
        make_lines). Palauttaa ja tulostaa.
        '''
        tulokset = {(v, s): self.laske(v, s) for v in vuodet for s in ('naiset', 'miehet')}
        fmt = lambda x: 'np.array([' + ','.join(repr(float(round(v, desimaalit))) for v in x) + '])'
        fmt2 = lambda X: 'np.array([' + ','.join(fmt(x)[9:-1] for x in X) + '])'
        rivit = ["\n### ['opiskelija in', 'opiskelija out'] (koulutusryhmät 0-2 x ikä 18-70)"]
        for k, vuosi in enumerate(vuodet):
            rivit.append(f"{'if' if k == 0 else 'elif'} self.year=={vuosi}:")
            for s in ('naiset', 'miehet'):
                rivit.append(f"    {s}_in={fmt2(tulokset[(vuosi, s)]['opiskelija in ryhmä'])}")
                rivit.append(f"    {s}_out={fmt2(tulokset[(vuosi, s)]['opiskelija out ryhmä'])}")
        rivit.append('''else:\n    print("Error: Unknown year in ['opiskelija in', 'opiskelija out']")''')
        for avaimet, paatteet in RATES_LOHKOT:
            rivit.append(f'\n### {list(avaimet)}')
            for k, vuosi in enumerate(vuodet):
                rivit.append(f"{'if' if k == 0 else 'elif'} self.year=={vuosi}:")
                for s in ('naiset', 'miehet'):
                    for avain, paate in zip(avaimet, paatteet):
                        rivit.append(f'    {s}{paate}={fmt(tulokset[(vuosi, s)][avain])}')
            rivit.append(f'else:\n    print("Error: Unknown year in {list(avaimet)}")')
        # get_student_share18_v12: opiskelijoiden osuus 18,0-vuotiaiden lähtötilassa koulutusryhmittäin
        rivit.append("\n### ['opiskelija 18.0 osuus']")
        for k, vuosi in enumerate(vuodet):
            rivit.append(f"{'if' if k == 0 else 'elif'} self.year=={vuosi}:")
            for s in ('naiset', 'miehet'):
                v = ','.join(repr(round(float(x), 6)) for x in tulokset[(vuosi, s)]['opiskelija 18.0 osuus ryhmä'])
                rivit.append(f"    {s}=np.array([{v}])")
        rivit.append('else:\n    naiset,miehet = None,None')
        teksti = '\n'.join(rivit)
        print(teksti)
        return teksti

    def tulosta_rates(self, vuosi: int) -> None:
        '''Tulostaa intensiteetit rates.py:n get_*_rate_v12-funktioiden muodossa.'''
        res = {s: self.laske(vuosi, s) for s in ('naiset', 'miehet')}
        fmt = lambda x: 'np.array([' + ','.join(f'{v:.8g}' for v in x) + '])'
        print(f"        ### ['opiskelija in', 'opiskelija out'] {vuosi} (koulutusryhmät 0-2)")
        for s in ('naiset', 'miehet'):
            for g in range(3):
                print(f'            {s}_in[{g}]={fmt(res[s]["opiskelija in ryhmä"][g])}')
                print(f'            {s}_out[{g}]={fmt(res[s]["opiskelija out ryhmä"][g])}')
        print(f"        ### ['outsider in', 'outsider out'] {vuosi}")
        for s in ('naiset', 'miehet'):
            print(f'            {s}_in={fmt(res[s]["outsider in"])}')
            print(f'            {s}_out={fmt(res[s]["outsider out"])}')
        for avain in ('tk in', 'syntyneet in'):
            print(f"        ### ['{avain}'] {vuosi}")
            for s in ('naiset', 'miehet'):
                print(f'            {s}_in={fmt(res[s][avain])}')


if __name__ == '__main__':
    vuosi = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    Intensiteetit().tulosta_rates(vuosi)
