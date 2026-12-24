'''
Opiskelijoiden muut poistumat mallissa (v12) simulointituloksista.

Excel-mallin (armyopiskelija v2) opiskelijoiden ulosvirta on kaikki opiskelusta poistuminen havaitun osuuden
muutoksesta. Mallissa osa opiskelijoista poistuu muiden mekanismien kautta kuin opiskelijoiden ulosvirta-
intensiteetin: työvoiman ulkopuolelle, vanhempainvapaalle (isät 90 %), sairauspäivärahalle (sairastuminen),
työkyvyttömyyseläkkeelle, ulkomaille sekä 10 vuoden opiskelurajan takia. Nämä mitataan simuloinnista, ja
intensiteetit_v12.py vähentää ne opiskelijoiden ulosvirrasta (Excelin vanhempainvapaa + outsider + tk -vähennyksen
sijaan), jolloin mallin kokonaispoistuma vastaa havaittua.

Työvoiman ulkopuoliset (tila 11) mitataan samoin: outsider-ajastimen laukeaminen (stay_outsider) vie tiloihin
OUTSIDER_TAVALLISET; muut poistumat (opiskelijaksi, vanhempainvapaalle, sairauspäivärahalle, ulkomaille,
työkyvyttömyyteen) ovat kilpailevia riskejä, jotka intensiteetit_v12.outsidermalli vähentää ulosvirrasta
(sarakkeet miehet_outsider, naiset_outsider).

Ulkomailta suoraan työvoiman ulkopuolelle saapuvat mitataan funktiolla arvioi_saapuvat ja tallennetaan vuosittain
välilehdelle "mallin_saapuvat" (tallenna_saapuvat); outsidermalli vähentää ne tarvittavasta sisäänvirrasta.

Käyttö: python mallin_poistumat.py tulokset [vuosi]
  esim. python mallin_poistumat.py ~/Github/fitting/v12/results/results_2025_combined 2025
Kirjoittaa välilehden "mallin_poistumat" tiedostoon intensiteettidata.xlsx.
'''
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

DATAFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intensiteettidata.xlsx')
MIN_AGE, MAX_AGE = 18, 70
STUDENT = 12
TAVALLISET = (0, 1, 10, 13)          # opiskelijoiden ulosvirran kohdetilat (stay_student)
OUTSIDER = 11
OUTSIDER_TAVALLISET = (0, 1, 2, 4, 7, 10, 13)  # stay_outsider ajastimen lauettua: työ, osa-aika, työttömyys, kht, eläke
EI_POISTUMAA = (15,)                 # kuolema ei ole poistumaa (osuudet elossa olevista)
OPISKELURAJA = 10.0                  # stay_student: opiskelu enintään 10 vuotta (p.tis < 10)
IKKUNA = 2                           # tasoitus: +-2 ikävuotta altistuksella painotettuna


def tasoita(lkm: np.ndarray, alt: np.ndarray) -> np.ndarray:
    '''Suhde lkm/alt +-IKKUNA ikävuoden ikkunassa altistuksella painotettuna (18-vuotiailla oma arvo).'''
    q = np.zeros(len(alt))
    for i in range(len(alt)):
        lo, hi = (0, 1) if i == 0 else (max(0, i - IKKUNA), min(len(alt), i + IKKUNA + 1))
        q[i] = np.sum(lkm[lo:hi]) / max(np.sum(alt[lo:hi]), 1e-12)
    return q


def arvioi(popempstate: np.ndarray, group: np.ndarray, timestep: float = 0.25) -> pd.DataFrame:
    '''
    Opiskelijoiden muiden poistumien vuosittainen todennäköisyys iän ja sukupuolen mukaan.
    popempstate: (aika, henkilöt) episodestatsin tilat; group: henkilön ryhmä (0-2 miehet, 3-5 naiset).
    '''
    S = np.asarray(popempstate)
    T = S.shape[0]
    ika = MIN_AGE + np.arange(T) * timestep
    kesto = np.zeros(S.shape)
    for t in range(1, T):
        kesto[t] = np.where(S[t] == STUDENT, np.where(S[t - 1] == STUDENT, kesto[t - 1] + timestep, timestep), 0.0)
    cur, nxt = S[:-1], S[1:]
    opisk = cur == STUDENT
    poistuu = opisk & (nxt != STUDENT) & ~np.isin(nxt, EI_POISTUMAA)
    muu = poistuu & (~np.isin(nxt, TAVALLISET) | (kesto[:-1] >= OPISKELURAJA - 1e-9))
    ikavuosi = np.floor(ika[:-1] + 1e-9).astype(int)
    tulos = {'ikä': np.arange(MIN_AGE, MAX_AGE + 1)}
    for nimi, gs in (('miehet', (0, 1, 2)), ('naiset', (3, 4, 5))):
        sel = np.isin(group, gs)
        alt = np.array([np.sum(opisk[ikavuosi == a][:, sel]) for a in tulos['ikä']], float)
        lkm = np.array([np.sum(muu[ikavuosi == a][:, sel]) for a in tulos['ikä']], float)
        q = tasoita(lkm, np.maximum(alt, 1.0))  # neljännesvuoden todennäköisyys
        tulos[nimi] = 1 - (1 - q) ** (1 / timestep)
        tulos[nimi + '_altistus'] = alt * timestep  # opiskelijavuosia
    # työvoiman ulkopuolisten muut poistumat (kilpaileva riski outsider-ajastimelle)
    ulk = cur == OUTSIDER
    muu_ulk = ulk & (nxt != OUTSIDER) & ~np.isin(nxt, EI_POISTUMAA) & ~np.isin(nxt, OUTSIDER_TAVALLISET)
    for nimi, gs in (('miehet', (0, 1, 2)), ('naiset', (3, 4, 5))):
        sel = np.isin(group, gs)
        alt = np.array([np.sum(ulk[ikavuosi == a][:, sel]) for a in tulos['ikä']], float)
        lkm = np.array([np.sum(muu_ulk[ikavuosi == a][:, sel]) for a in tulos['ikä']], float)
        q = tasoita(lkm, np.maximum(alt, 1.0))
        tulos[nimi + '_outsider'] = 1 - (1 - q) ** (1 / timestep)
        tulos[nimi + '_outsider_altistus'] = alt * timestep
    return pd.DataFrame(tulos)


def arvioi_saapuvat(popempstate: np.ndarray, group: np.ndarray, timestep: float = 0.25) -> dict:
    '''
    Ulkomailta suoraan työvoiman ulkopuolelle saapuvien (maahanmuuttajat ja paluumuuttajat) vaikutus outsider-osuuteen
    vuodessa iän ja sukupuolen mukaan: (A11 - G*(A - E))/N, missä A11 = saapuvat tilaan 11, A = kaikki saapuvat,
    E = maastamuuttavat, G = outsider-osuus ja N = Suomessa asuvat. Outsiderien oma maastamuutto on jo arvioi-funktion
    muissa poistumissa. Ennen saapumista maahanmuuttaja on väestötaulukossa tilassa 15, ulkomailla oleva tilassa 18.
    '''
    S = np.asarray(popempstate)
    cur, nxt = S[:-1], S[1:]
    asuu = ~np.isin(cur, (15, 18))
    saapuu = ~asuu & ~np.isin(nxt, (15, 18))
    lahtee = asuu & (nxt == 18)
    ikavuosi = np.floor(MIN_AGE + np.arange(S.shape[0] - 1) * timestep + 1e-9).astype(int)
    tulos = {}
    for nimi, gs in (('miehet', (0, 1, 2)), ('naiset', (3, 4, 5))):
        sel = np.isin(group, gs)
        lkm = lambda X: np.array([np.sum(X[ikavuosi == a][:, sel]) for a in range(MIN_AGE, MAX_AGE + 1)], float)
        N, A11 = lkm(asuu), lkm(saapuu & (nxt == OUTSIDER))
        G = tasoita(lkm(cur == OUTSIDER), np.maximum(N, 1.0))
        tulos[nimi] = tasoita(A11 - G * (lkm(saapuu) - lkm(lahtee)), np.maximum(N, 1.0)) / timestep
    return tulos


def tallenna_saapuvat(tulokset: dict, datafile: str = DATAFILE) -> None:
    '''Kirjoittaa välilehden mallin_saapuvat: ikä ja sarakkeet "VUOSI SUKUPUOLI". tulokset: {vuosi: arvioi_saapuvat(...)}.'''
    wb = openpyxl.load_workbook(datafile)
    if 'mallin_saapuvat' in wb.sheetnames:
        del wb['mallin_saapuvat']
    ws = wb.create_sheet('mallin_saapuvat', 3)
    avaimet = [(v, s) for v in sorted(tulokset) for s in ('miehet', 'naiset')]
    ws.append(['ikä'] + [f'{v} {s}' for v, s in avaimet])
    for i, a in enumerate(range(MIN_AGE, MAX_AGE + 1)):
        ws.append([a] + [float(tulokset[v][s][i]) for v, s in avaimet])
    wb.save(datafile)


def arvioi_saapuvat_opiskelijat(popempstate: np.ndarray, group: np.ndarray, timestep: float = 0.25) -> dict:
    '''
    Ulkomailta suoraan opiskelijoiksi saapuvien vaikutus opiskelijaosuuteen vuodessa koulutusryhmittäin (3 x ikä) kuten
    arvioi_saapuvat: (A12 - F*(A - E))/N, missä F on ryhmän opiskelijaosuus.
    '''
    S = np.asarray(popempstate)
    cur, nxt = S[:-1], S[1:]
    asuu = ~np.isin(cur, (15, 18))
    saapuu = ~asuu & ~np.isin(nxt, (15, 18))
    lahtee = asuu & (nxt == 18)
    ikavuosi = np.floor(MIN_AGE + np.arange(S.shape[0] - 1) * timestep + 1e-9).astype(int)
    summat = lambda X: np.array([[np.sum(X[ikavuosi == a][:, np.asarray(group) == g]) for a in range(MIN_AGE, MAX_AGE + 1)]
                                 for g in range(6)], float)
    N, A12, A, E, O = (summat(X) for X in (asuu, saapuu & (nxt == STUDENT), saapuu, lahtee, cur == STUDENT))
    tulos = np.zeros((6, MAX_AGE - MIN_AGE + 1))
    for g in range(6):
        F = O[g] / np.maximum(N[g], 1.0)
        tulos[g] = tasoita(A12[g] - F * (A[g] - E[g]), np.maximum(N[g], 1.0)) / timestep
    return {'miehet': tulos[:3], 'naiset': tulos[3:]}


def tallenna_saapuvat_opiskelijat(tulokset: dict, datafile: str = DATAFILE) -> None:
    '''Kirjoittaa välilehden mallin_saapuvat_opisk: ikä ja sarakkeet "VUOSI SUKUPUOLI RYHMÄ".'''
    wb = openpyxl.load_workbook(datafile)
    if 'mallin_saapuvat_opisk' in wb.sheetnames:
        del wb['mallin_saapuvat_opisk']
    ws = wb.create_sheet('mallin_saapuvat_opisk', wb.sheetnames.index('mallin_poistumat') + 1)
    avaimet = [(v, s, g) for v in sorted(tulokset) for s in ('miehet', 'naiset') for g in range(3)]
    ws.append(['ikä'] + [f'{v} {s} {g}' for v, s, g in avaimet])
    for i, a in enumerate(range(MIN_AGE, MAX_AGE + 1)):
        ws.append([a] + [float(tulokset[v][s][g][i]) for v, s, g in avaimet])
    wb.save(datafile)


def tallenna(df: pd.DataFrame, lahde: str, datafile: str = DATAFILE) -> None:
    wb = openpyxl.load_workbook(datafile)
    if 'mallin_poistumat' in wb.sheetnames:
        del wb['mallin_poistumat']
    ws = wb.create_sheet('mallin_poistumat', 2)
    ws.append(list(df.columns) + ['', 'lähde'])
    for k, rivi in enumerate(df.itertuples(index=False)):
        ws.append([float(v) for v in rivi] + (['', lahde] if k == 0 else []))
    wb.save(datafile)


if __name__ == '__main__':
    from lifecycle_rl import Lifecycle
    tulokset = sys.argv[1]
    vuosi = int(sys.argv[2]) if len(sys.argv) > 2 else 2025
    cc = Lifecycle(env='unemployment-v12', mortality=True, perustulo=False, include_putki=True, library=3, year=vuosi,
                   include_ove=True, unemp_limit_reemp=True, silent=True, save_pop=True,
                   include_immigration=True, include_emigration=True)
    cc.load_sim(tulokset)
    e = cc.episodestats
    df = arvioi(e.popempstate, np.asarray(e.infostats_group).reshape(-1), cc.timestep)
    tallenna(df, f'{os.path.abspath(tulokset)} ({e.popempstate.shape[1]} henkeä)')
    print(df[['ikä', 'miehet', 'naiset', 'miehet_altistus',
              'naiset_altistus', 'miehet_outsider', 'naiset_outsider']].round(3).to_string(index=False))
