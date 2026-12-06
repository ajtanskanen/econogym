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


# muut-csv:n sarakkeet (get_muut) -> intensiteettidata.xlsx:n sarakkeet
MUUT_SARAKKEET = {'kht_osuus': 'vv_ulkopuolella', 'vv_osuus': 'vv_tyovoimassa', 'sv_osuus': 'sv_tyovoimassa'}
SUKUPUOLI_PAATE = {'miehet': 'm', 'naiset': 'n'}
RATES_LOHKOT = ((('opiskelija in', 'opiskelija out'), ('_in', '_out')),
                (('outsider in', 'outsider out'), ('_in', '_out')),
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
    def __init__(self, datafile: str = DATAFILE, ulkopuoliset_opiskelijoiksi: bool = True):
        '''
        ulkopuoliset_opiskelijoiksi: opiskelijaksi siirtyvien pohjaan kuuluvat myös työvoiman ulkopuoliset
        (v12, työkirjat 2025). False = vuosien 2018-2024 ja 2026 työkirjojen tapa (vain muut kuin ulkopuoliset).
        '''
        self.datafile = datafile
        self.ulkopuoliset_opiskelijoiksi = ulkopuoliset_opiskelijoiksi
        self.parametrit = pd.read_excel(datafile, sheet_name='parametrit')

    def lue(self, vuosi: int, sukupuoli: str) -> pd.DataFrame:
        df = pd.read_excel(self.datafile, sheet_name=f'{vuosi} {sukupuoli}')
        assert list(df['ikä']) == list(range(MIN_AGE, MAX_AGE + 1)), 'ikärivit 18-70 puuttuvat'
        return df

    def parametri(self, vuosi: int, sukupuoli: str, nimi: str) -> float:
        p = self.parametrit
        rivi = p[(p['vuosi'] == vuosi) & (p['sukupuoli'] == sukupuoli)]
        assert len(rivi) == 1, (vuosi, sukupuoli)
        return float(rivi[nimi].iloc[0])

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
        riskiväestöön, kerrottuna kalibrointikertoimella. Ikävuodesta 61 (Excel-rivi 48) eteenpäin alkavuus
        ekstrapoloidaan neljän vuoden keskimääräisillä muutoksilla.
        '''
        n = N_AGES
        C = o['tk']
        E = np.append(C[1:], 0.0) - C                                # viimeisen jälkeen tyhjä solu = 0
        H = o['työlliset'] + o['työttömät'] + o['opiskelijat'] + o['muut_ulkopuolella'] - o['työkyvyttömät'] - o['sv']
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
    def syntyneet(df: pd.DataFrame) -> np.ndarray:
        '''Syntyvyys: elävänä syntyneet / naisia äidin iän mukaan (ikä 18-54, muuten 0).'''
        F = np.zeros(N_AGES)
        k = BIRTH_MAX_AGE - MIN_AGE + 1
        F[:k] = df['syntyneet'].to_numpy(float)[:k] / df['naisia'].to_numpy(float)[:k]
        return F

    @staticmethod
    def outsidermalli(o: dict, opisk: np.ndarray, tk: np.ndarray, vanhvapaa: np.ndarray):
        '''
        Työvoiman ulkopuoliset (ilman kotihoidontukea). Osuuden kasvu on sisäänvirtaa muista ja opiskelijoista,
        lasku ulosvirtaa. Lisäksi peruslisävirta (enintään 0,2) molempiin suuntiin; ulosvirrasta vähennetään
        tk:lle ja vanhempainvapaalle siirtyvät. Palauttaa (sisään, ulos).
        '''
        n = N_AGES
        G = np.maximum(0.0, o['muut_ulkopuolella'] - o['kht'])
        kf = FLOW_MAX_AGE - MIN_AGE + 1
        H = np.zeros(n)
        H[:kf] = G[1:kf + 1] - G[:kf]
        L = opisk + o['muut']
        with np.errstate(divide='ignore', invalid='ignore'):
            Nu = np.where(H < 0, -H / G, 0.0)
            Os = np.where(H > 0, H / L, 0.0)
            S = np.where(G < OUTSIDER_TYHJA, 1.0, np.minimum(OUTSIDER_LISAVIRTA, 1 - Nu))
            T = S * G / L
        Q = np.zeros(n)
        Q[:kf] = vanhvapaa[:kf]
        ulos = np.maximum(Nu + S - tk - Q, 0.0)
        sisaan = T + Os
        return sisaan, ulos

    @staticmethod
    def armyopiskelija(o: dict, lisavirta: np.ndarray, tk: np.ndarray, vanhvapaa: np.ndarray,
                       outsider_in: np.ndarray, ulkopuoliset: bool = True):
        '''
        Opiskelijat ja varusmiehet. Osuuden lasku on ulosvirtaa, kasvu sisäänvirtaa muista ja työvoiman
        ulkopuolisista. Lisäksi peruslisävirta ulos ja vastaava sisäänvirta; ulosvirrasta vähennetään suoraan
        vanhempainvapaalle, työvoiman ulkopuolelle ja tk:lle siirtyvät. Palauttaa (sisään, ulos).
        '''
        n = N_AGES
        kf = FLOW_MAX_AGE - MIN_AGE + 1
        F = o['opiskelijat'] + o['varusmiehet']
        I = o['muut'] + o['muut_ulkopuolella'] if ulkopuoliset else o['muut'].copy()  # v12: myös ulkopuoliset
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
        ulos = np.maximum(0.0, M + T - (O + P + tk))
        sisaan = U + N
        return sisaan, ulos

    def laske(self, vuosi: int, sukupuoli: str) -> dict:
        '''Intensiteetit-välilehti: vuosittaiset intensiteetit ikävuosille 18-70.'''
        df = self.lue(vuosi, sukupuoli)
        o = self.osuudet(df)
        tk = self.tkmalli3(o, self.parametri(vuosi, sukupuoli, 'tk_kerroin'), sukupuoli)
        synt = self.syntyneet(df)
        if sukupuoli == 'miehet':
            vanhvapaa = synt * self.parametri(vuosi, sukupuoli, 'miesten_osallistumiskerroin')
        else:
            vanhvapaa = synt
        opisk = o['opiskelijat'] + o['varusmiehet']
        out_in, out_out = self.outsidermalli(o, opisk, tk, vanhvapaa)
        op_in, op_out = self.armyopiskelija(o, df['opiskelu_lisävirta_ulos'].to_numpy(float), tk, vanhvapaa, out_in,
                                            self.ulkopuoliset_opiskelijoiksi)
        return {'ikä': np.arange(MIN_AGE, MAX_AGE + 1),
                'opiskelija in': op_in, 'opiskelija out': op_out,
                'outsider in': out_in, 'outsider out': out_out,
                'tk in': tk, 'syntyneet in': synt}

    def rates_koodi(self, vuodet, desimaalit: int = 8) -> str:
        '''
        rates.py:n get_student_rate_v12-, get_outsider_rate_v12-, get_eff_disab_rate_v11- ja get_birth_rate_v11
        -funktioiden if/elif-lohkot annetuille vuosille (kuten konversio_v12.ipynb:n make_lines). Palauttaa ja tulostaa.
        '''
        tulokset = {(v, s): self.laske(v, s) for v in vuodet for s in ('naiset', 'miehet')}
        fmt = lambda x: 'np.array([' + ','.join(repr(float(round(v, desimaalit))) for v in x) + '])'
        rivit = []
        for avaimet, paatteet in RATES_LOHKOT:
            rivit.append(f'\n### {list(avaimet)}')
            for k, vuosi in enumerate(vuodet):
                rivit.append(f"{'if' if k == 0 else 'elif'} self.year=={vuosi}:")
                for s in ('naiset', 'miehet'):
                    for avain, paate in zip(avaimet, paatteet):
                        rivit.append(f'    {s}{paate}={fmt(tulokset[(vuosi, s)][avain])}')
            rivit.append(f'else:\n    print("Error: Unknown year in {list(avaimet)}")')
        teksti = '\n'.join(rivit)
        print(teksti)
        return teksti

    def tulosta_rates(self, vuosi: int) -> None:
        '''Tulostaa intensiteetit rates.py:n get_*_rate_v12-funktioiden muodossa.'''
        res = {s: self.laske(vuosi, s) for s in ('naiset', 'miehet')}
        fmt = lambda x: 'np.array([' + ','.join(f'{v:.8g}' for v in x) + '])'
        for nimi, avain in (('opiskelija', 'opiskelija'), ('outsider', 'outsider')):
            print(f"        ### ['{nimi} in', '{nimi} out'] {vuosi}")
            for s in ('naiset', 'miehet'):
                print(f'            {s}_in={fmt(res[s][avain + " in"])}')
                print(f'            {s}_out={fmt(res[s][avain + " out"])}')
        for avain in ('tk in', 'syntyneet in'):
            print(f"        ### ['{avain}'] {vuosi}")
            for s in ('naiset', 'miehet'):
                print(f'            {s}_in={fmt(res[s][avain])}')


if __name__ == '__main__':
    vuosi = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
    Intensiteetit().tulosta_rates(vuosi)
