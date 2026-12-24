"""

    unemployment_v12
    

    Gym module implementing the Finnish social security including earnings-related components,
    e.g., the unemployment benefit

    - sisältää täyden tuen lapsille
    - mukana myös puolisot (as first-class citizens)
    - arvonlisävero toteutettu
    - full scale kotitaloudet mukana

    Spouse:
    - has same the group modified by gender
    - has the same age
    - has the same children
    - has independent wage and all other state parameters (a first class operator)

    v6 modifies v5 so that the length of life is known at birth
    v7 adds time until disability, time until marriage/divorce, time until having a child as a state variable
    - this should improve fit
    v8 revised fit
    v9 
    - alimony slightly improved
    - child support fixed
    - refitted reemp probs + career impact
    v10
    - enables estimation of retirement age changes
    v11
    - refitting reemp probs
    - reduced complexity of reemp probs
    - inflation now influences minimum salary
    - recalibrated groups, now better balanced
    v12
    - uusi ACKTR SB3:n kanssa
    - siirtymä GYM:istä GYMNASIUM:iin
    - henkilöt dataclasseiksi
    - työsuhde-lippu tilassa: äitiysvapaa (5), isyysvapaa (6), kotihoidontuki (7) ja sairausloma (14) huomioivat
      työsuhteen; aiemmat tilat 16 ja 17 korvattu lipulla (tilastoinnissa edelleen 16 ja 17)

    fully random events still include:
    - next salary
    - transition from sick leave to disability
    - transition to studying and outside the labor force

    genders are here fixed: main is a man and spouse is a woman (to be improved later)
    - this enables a smaller state space
    - more flexible groups available

"""

import math
import bisect
import itertools
import gymnasium as gym # type: ignore
from gymnasium import spaces, logger, utils, error # type: ignore
from gymnasium.utils import seeding # type: ignore
import numpy as np # type: ignore
import fin_benefits # type: ignore
from . rates import Rates
from dataclasses import replace as dc_replace
from . person_v12 import Person
from . infostate_v12 import Infostate_v12, PersonHistory
from scipy.interpolate import interp1d # type: ignore
from . util import compare_q_print,crosscheck_print,test_var
#from . wages_v1 import Wages_v1
#from . wages_v2 import Wages_v2
from . wages_v3 import Wages_v3
from . state_v12 import Statevector_v12
from typing import Optional, List, Tuple
#from . infostate_v5 import Infostate

# class StayDict(dict):
#     '''
#     Apuluokka, jonka avulla tehdään virheenkorjausta
#     '''
#     def __missing__(self, key):
#         return 'Unknown state '+key


class UnemploymentEnv_v12(gym.Env):
    """
    Description:
        The Finnish Unemployment Pension Scheme

    Source:
        This environment corresponds to the environment of the Finnish Social Security

    Observation:
        Type: Box(17)  UPDATE! Sama puolisolle
        Num    Observation                Min           Max
        0    Employment status             0             12
        1    Ryhmä                         0              6
        2    time-in-state                 0              2
        3    Accrued old-age pension       0            inf
        4    Paid old-age pension          0            inf
        5    Salary                        0            inf
        6    Age                          25             69
        7    työssä-olo-Ehto               0          28/12
        8    työuran kesto                 0             50
        9    työstä pois (aika)            0            100 OK?
       10    Irtisanottu                   0              1
       11    Käytetty työttämyyskorvausaika
       12    Palkka-alennus
       13    Aika työttämänä ve-iässä
       14    TOE-ajan palkka (tuleva)
       15    Ansiosid. tt-etuuden perustepalkka
       16    OVE maksussa
       ..
       spouse ..
       ..
       5x    Preferenssikohina, jos halutaan

    Employment states:
        Type: Int
        Num     State
        0   Earnings-related Unemployed * 
        1   Full time work * 
        2   Retired * 
        3   Disabled * 
        4   Extended earnings-related unemployment * 
        5   Mother's leave, employed *
        6   Father's leave *
        7   Support for taking care of children at home *
        8   Retired working part-time * 
        9   Retired working full-time * 
        10  Part-time work * 
        11  Outside of work-force *
        12  Student or in the army *
        13  Earnings-unrelated Unemployment (työmarkkinatuki) * 
        14  Sickness benefit (työsuhde-lippu: onko työpaikka, johon palata) *
        15  Dead
        (äitiysvapaa 5, isyysvapaa 6, kotihoidontuki 7 ja sairausloma 14 huomioivat työsuhteen Person.tyosuhde-lipusta;
         tilastoinnissa (stats_state) äitiysvapaa, sairausloma ja isyysvapaa ilman työsuhdetta kirjataan tiloiksi 16, 17 ja 19)

    Actions:
        These really depend on the state (see function step)

        Type: Discrete(4)
        Num    Action
        0    Stay in the current state
        1    Switch to the other state (work -> unemployed; unemployed -> work)
        2    Retire if >=min_retirementage
        3    Some other transition
        4    Ove etc

    Reward:
        Reward is the sum of wage and benefit for every step taken, including the termination step

    Starting State:
        Starting state in unemployed at age 18

    Step:
        Each step corresponds to three months in time (0.25 years)

    Episode Termination:
        Age 70
    """

    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second' : 50
    }

    def __init__(self,**kwargs) -> None:
        '''
        Alkurutiinit
        '''
        super().__init__()

        #self.reward_range = [0,100]

        self.setup_default_params()

        # No render mode set
        self.render_mode = None

        # No render mode set
        self.reward_range = (0,10)
        self.timestep: float = 0.25
        self.max_age: float = 90
        self.min_age: float = 18
        self.year: int=2025

        # sets parameters based on kwargs
        self.set_parameters(**kwargs)

        self.gamma = self.annual_gamma #** self.timestep # discounting, no scaling! muuten RL saa väärän gamman
        self.palkkakerroin = (0.8*1.0 + 0.2*1.0/self.reaalinen_palkkojenkasvu)**self.timestep
        self.elakeindeksi = (0.2*1.0 + 0.8*1.0/self.reaalinen_palkkojenkasvu)**self.timestep
        self.kelaindeksi = (0.5*1.0 + 0.5*1.0/self.reaalinen_palkkojenkasvu)**self.timestep # oletetaan, että KELA-indeksi = PTS: 50-50-indeksi
        self.n_age = self.max_age-self.min_age+1
        self.inv_timestep = int(np.round(1/self.timestep)) # pitäisi olla kokonaisluku
        self.n_time = int(np.round((self.n_age-1)*self.inv_timestep))+1

        # karttumaprosentit
        if self.scale_tyel_accrual:
            acc_scaling=1.0+self.scale_additional_tyel_accrual
        else:
            acc_scaling=1

        # scaling for reward, corresponds to temperature in softmax
        self.temperature = 0.10

        self.acc=0.015*self.timestep*acc_scaling
        self.acc_sv=0.62 # sairauspäiväraja, ei skaalata
        if self.year > 2025:
            self.acc_over_52 = self.acc
        else:
            self.acc_over_52 = 0.017*self.timestep*acc_scaling

        self.acc_family=1.17*self.acc
        self.acc_unemp=0.75*self.acc

        self.log_utility_params()

        #self.n_age = self.max_age-self.min_age+1

        if not self.train: # get stats right
            self.mortstop=False

        if self.train: # get stats right
            self.include_emtr=False

        if not self.randomness:
            self.include_npv_mort=False

        if not self.silent:
            if self.mortstop:
                print('Mortality included, stopped')
            else:
                print('Mortality included, not stopped')

        if self.include_emigration:
            self.n_empl=17 # työmarkkinatilat 0-16, 16 = ulkomailla (maastamuuttanut); työsuhde on erillinen lippu (Person.tyosuhde)
            self.n_stats_empl=20 # tilastoinnin tilat 0-19: 16, 17 ja 19 kuten alla, 18 = ulkomailla (stats_state)
        else:
            self.n_empl=16 # työmarkkinatilat 0-15; työsuhde on erillinen lippu (Person.tyosuhde)
            self.n_stats_empl=20 # tilastoinnin tilat 0-19: 16 = äitiysvapaa ilman työsuhdetta, 17 = sairausloma ilman työsuhdetta,
                                 # 18 = ulkomailla (ei käytössä ilman maastamuuttoa), 19 = isyysvapaa ilman työsuhdetta (stats_state)

        if self.include_ove:
            self.n_actions=5
            self.n_spouse_actions = self.n_actions
        else:
            self.n_actions=5
            self.n_spouse_actions = self.n_actions

        self.include_savings=False
        if self.include_savings:
            self.n_savings=41 # -5,-4,-3,-2,-1,0,1,2,3,4,5
            self.mid_sav_act=np.floor(self.n_savings/2)

            if self.include_parttimeactions:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_parttime_action,self.n_parttime_action,self.n_savings,self.n_savings])
                self.parttime_actions = self.setup_parttime_actions()
            else:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_savings,self.n_savings])
                self.parttime_actions = self.setup_parttime_actions(debug=True)
        else:
            if self.include_parttimeactions:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_parttime_action,self.n_parttime_action])
                self.parttime_actions = self.setup_parttime_actions()
            else:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions])
                self.parttime_actions = self.setup_parttime_actions(debug=True)

        self.states=Statevector_v12(self.n_empl,self.n_groups_encoding,self.n_parttime_action,self.include_mort,self.get_paid_wage,
                                    include_asumisaika=self.include_immigration or self.include_emigration,
                                    include_tausta=self.include_immigration or self.include_emigration,
                                    include_time_to_abroad=self.include_emigration)
        self.set_year(self.year)

        #self.setup_state_encoding()
        self.low,self.high = self.states.set_state_limits()

        #self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions])
        self.observation_space = spaces.Box(self.low, self.high, dtype=np.float32)

        if self.use_sigma_reduction:
            self.update_wage_reduction = self.update_wage_reduction_sigma
        else:
            self.update_wage_reduction = self.update_wage_reduction_baseline

        #self.seed()
        self.viewer = None
        self.state = None

        self.steps_beyond_done = None

        # normitetaan työttämyysjaksot askelvälin (0.25) monikerroiksi
        scale=21.5*12
        self.apvkesto300=np.round(self.ansiopvraha_kesto300/scale/self.timestep)*self.timestep
        self.apvkesto400=np.round(self.ansiopvraha_kesto400/scale/self.timestep)*self.timestep
        self.apvkesto500=np.round(self.ansiopvraha_kesto500/scale/self.timestep)*self.timestep

        self.init_inforate()

        if not self.silent:
            self.explain()

        if self.plotdebug:
            self.states.unit_test_code_decode()
            self.test_swap(n=10)

    def map_save_action(self,sav_act: int) -> float:
        '''
        Muuntaa säästämistoiminnon indeksin säästöasteeksi (keskikohta = 0).
        '''
        if sav_act>0:
            s=(sav_act-self.mid_sav_act)/100*2
        else:
            s=(sav_act-self.mid_sav_act)/self.mid_sav_act

        return s

    def setup_parttime_actions(self,debug: bool = False):
        '''
        Työaikavaihtoehdot (osuus 40 h:sta) kullekin työmarkkinatilalle; työn ulkopuolisissa tiloissa nolla.
        '''
        actions=np.zeros((self.n_stats_empl,3)) # rivit myös tilastoinnin tiloille 16 ja 17
        if debug:
            work_actions=np.array([40/40,40/40,40/40])
            parttimework_actions=np.array([20/40,20/40,20/40])
            actions[1,:] = work_actions
            actions[8,:] = parttimework_actions
            actions[9,:] = work_actions
            actions[10,:] = parttimework_actions
        else:
            out_of_work_actions=np.array([0/40,0/40,0/40])
            actions[0,:] = out_of_work_actions
            actions[1,:] = np.array([32/40,40/40,48/40])
            actions[2,:] = out_of_work_actions
            actions[3,:] = out_of_work_actions
            actions[4,:] = out_of_work_actions
            actions[5,:] = out_of_work_actions
            actions[16,:] = out_of_work_actions # tilastoinnin tila: äitiysvapaa ilman työsuhdetta
            actions[17,:] = out_of_work_actions # tilastoinnin tila: sairausloma ilman työsuhdetta
            actions[19,:] = out_of_work_actions # tilastoinnin tila: isyysvapaa ilman työsuhdetta
            actions[6,:] = out_of_work_actions
            actions[7,:] = out_of_work_actions
            actions[8,:] = np.array([8/40,16/40,24/40])
            actions[9,:] = np.array([32/40,40/40,48/40])
            actions[10,:] = np.array([8/40,16/40,24/40])
            actions[11,:] = out_of_work_actions
            actions[12,:] = out_of_work_actions # opiskelija # np.array([0/40,8/40,16/40])
            actions[13,:] = out_of_work_actions
            actions[14,:] = out_of_work_actions
            actions[15,:] = out_of_work_actions
            #actions[16,:] = np.array([0/40,8/40,16/40])

        return actions

    def setup_default_params(self):
        # käytetäänkä exp/log-muunnosta tiloissa vai ei?
        '''
        Asettaa ympäristön oletusparametrit (työttömyysturva, eläkkeet, vapaat, mallin valinnat).
        set_parameters voi ylikirjoittaa ne.
        '''
        self.dis_ratio=0
        self.nnn=0

        # male low income, male mid, male high, female low, female mid, female high income
        self.n_groups=6
        self.n_groups_encoding=3 # 3+3 = 6
        self.deterministic=False

        #self.osaaikatyonteko=0.65 # = 6kk
        self.ansiopvraha_toe: float=0.5 # = 6kk
        self.toimeentulotuki_karenssialennus_alkaen: int=2026 # 1.2.2026 alkaen toimeentulotuen perusosaa voi alentaa karenssin ajalta
        self.karenssi_kesto: float=45/365 # työstä eroamisen korvaukseton määräaika 45 pv (TTL 2a:1, työsuhde > 5 pv)
        self.omavastuuaika: float=7 # ansiopäivärahan omavastuuaika, maksupäivää kerran enimmäisajan alussa
        # työmarkkinatuen odotusaika 21 viikkoa (TTL 7:4): vain ilman ammatillista koulutusta, iästä riippumatta,
        # kerran; ei koske ansiopäivärahaa. Koulutuksen korvike: opiskeluaika humancapital (vuotta).
        self.tmtuki_odotusaika: float=21/52
        self.odotusaika_koulutusraja: float=2.5
        # sairauspäivärahalta (14) palaaminen omaan työsuhteeseen; oletusarvoja, kalibroitava
        self.sv_tyohon_paluu_lyhyt: float=0.95 # alle 3 kk sairausjakson jälkeen
        self.sv_tyohon_paluu_pitka: float=0.80 # noin vuoden sairausjakson jälkeen (tk-eläkkeelle siirtyneet jo poistettu)
        # perheistä 87 % prosenttia on käyttänyt hoitovapaata
        self.mies_jatkaa_kotihoidontuelle: float=0.05 # 5 % koko isyysvapaan käyttäneistä menee myös kotihoidontuelle
        self.nainen_jatkaa_kotihoidontuelle: float=0.30 # 20 % koko äitiysvapaan käyttäneistä menee myös kotihoidontuelle
        self.aitiysvapaa_pois: float=0.02 # per 3 kk
        self.tyohistoria_tyottputki: float=10.0 # vuotta. vähimmäistyöura putkeenpääsylle (oikeasti 5 v ed. 20 v aikana; tässä työura 35 v, josta 10 v)
        self.kht_kesto: float=2.0 # kotihoidontuen kesto 2 v, ei tsekata tarkkaan. (vain se että on alle 3v lapsi)
        self.tyohistoria_vaatimus: float=3.0 # 3 vuotta
        self.tyohistoria_vaatimus500: float=10.0 # p.o. 5 vuotta 20v aikana; 10v tarkoittaa, että 18-38 välin ollut töissä + 5v/20v
        self.ansiopvraha_kesto400: float=400 # päivää
        self.ansiopvraha_kesto300: float=300 # päivää
        self.ansiopvraha_kesto500: float=500 # päivää
        self.minage_500: float=58 # minimi-ikä 500 päivälle
        self.min_salary:float=1100*12 
        self.retage70:bool = False # nostetaanko eläkeikä nopeasti 70:een
        self.eak70:bool = True # korjataanko eak kun ve muuttuu, jos reatage70
        self.tulevaaika70:bool = True # mihin asti tuleva aika lasketaan? 65 vai 70? vain jos reatage70

        self.update_disab_wage_reduction=False # True # päivitä wage reduction, vaikka henkilö on työkyvyttömyyseläkkeellä

        self.map_stays={0: self.stay_unemployed,  1: self.stay_fulltime,         2: self.stay_retired,       3: self.stay_disabled,
                        4: self.stay_pipeline,    5: self.stay_motherleave,      6: self.stay_fatherleave,   7: self.stay_kht,
                        8: self.stay_oa_parttime, 9: self.stay_oa_fulltime,     10: self.stay_parttime,     11: self.stay_outsider,
                       12: self.stay_student,    13: self.stay_tyomarkkinatuki, 14: self.stay_svpaivaraha,
                       16: self.stay_abroad}


        self.timestep=0.25
        self.log_utility_scale=50.0 # log_utility jakaa hyödyn tällä; myös terminal_index_shift käyttää tätä
        self.max_age=90
        self.min_age=18
        self.min_retirementage=63.5 #65
        self.max_retirementage=68 # 70
        self.max_unemploymentbenefitage=65
        self.max_svbenefitage=65

        self.syntymavuosi=1980
        #self.elinaikakerroin=0.925 # etk:n arvio 1962 syntyneille
        self.elinaikakerroin=0.96344 # vuoden 2017 kuolleisuutta käytettäessä myös elinaikakerroin on sieltä
        #self.elinaikakerroin = self.laske_elinaikakerroin(self.syntymavuosi)

        self.reaalinen_palkkojenkasvu=1.016

        # exploration does not really work here due to the use of history
        #self.reset_exploration_go=False
        #self.reset_exploration_ratio=0.4

        self.train:bool=False
        self.include_parttimeactions:bool=True
        self.include_spouses:bool=True # Puolisot mukana?
        self.include_mort:bool=True # onko kuolleisuus mukana laskelmissa
        self.include_npv_mort:bool=False # onko kuolleisuus eläkeaikana mukana laskelmissa
        #self.include_preferencenoise:bool=True # onko työllisyyspreferenssissä hajonta mukana
        self.perustulo:bool=False # onko Kelan perustulo laskelmissa
        self.universalcredit:bool=False # Yleistuki
        self.randomness:bool=True # onko stokastiikka mukana
        self.mortstop:bool=False # pysäytä kuolleisuuden jälkeen
        self.include_putki:bool=True # työttämyysputki mukana
        self.include_pinkslip:bool=True # irtisanomiset mukana
        self.use_sigma_reduction:bool=True # kumpi palkkareduktio
        self.include_kansanelake:bool=True
        self.include_takuuelake:bool=True
        # Preferenssit ovat lähes pysyviä: rho=0.99/Q (~0.96/v, puoliintumisaika ~17 v).
        # Innovaation hajonta valitaan niin, että stationäärinen hajonta = alkuhajonta: std = ini_std*sqrt(1-rho^2)
        self.preferencenoise_men_ini_std:float=0.15 # aiemmin 0.3, joka tuotti liikaa osa-aikatyötä
        self.preferencenoise_men_rho:float=0.99 # per Q
        self.preferencenoise_men_std:float=self.preferencenoise_men_ini_std*math.sqrt(1.0-self.preferencenoise_men_rho**2) # per Q, ~0.021
        self.preferencenoise_women_ini_std:float=0.2
        self.preferencenoise_women_rho:float=0.99 # per Q
        self.preferencenoise_women_std:float=self.preferencenoise_women_ini_std*math.sqrt(1.0-self.preferencenoise_women_rho**2) # per Q, ~0.028
        self.marriage_prefnoise_beta:float=0.5 # naimisiinmenon intensiteetti * exp(-beta*prefnoise); prefnoise=+1 -> 0.61x, -1 -> 1.65x
        self.outsider_prefnoise_beta:float=0.5 # outsideriksi siirtymisen intensiteetti * exp(-beta*prefnoise); prefnoise=+1 -> 0.61x, -1 -> 1.65x
        self.pinkslip_prefnoise_beta:float=0.5 # irtisanomistodennäköisyys * exp(-beta*prefnoise); prefnoise=+1 -> 0.61x, -1 -> 1.65x
        self.silent:bool=False
        self.include_emtr:bool=False
        # pariskunnan kulutuksen ekvivalenssiasteikko: kummankin puolison kulutus = N/couple_equivalence_scale
        # (OECD muunneltu: 1.5; 2.0 = ei mittakaavaetuja)
        self.couple_equivalence_scale: float=1.5
        # sairauspoissaolojen alkavuuden kerroin 63-65-vuotiaille: muuten sv-päivärahalla ilman työsuhdetta (tila 17)
        # olevien osuus kasvaa ennen eläkeikää tilastoon nähden liian suureksi
        self.sv_onset_factor_63_65: float=0.5
        # tk-alkavuuden tasokerroin (miehet, naiset); toteutuva tk-virta = dfactor*tk_factor*tk in (rates.get_eff_disab_rate_v11, shift_half)
        # kalibroitu 22.12.2026: tk-osuus 55-62 v vastaa dataa keskimäärin 2018-2026 korjatulla riskiväestöllä (tk in, 22.12.2026)
        self.tk_factor: tuple=(0.96,0.93)

        self.additional_income_tax=0
        self.additional_income_tax_high=0
        self.additional_tyel_premium=0
        self.additional_kunnallisvero=0
        self.scale_tyel_accrual:bool=False
        self.scale_additional_tyel_accrual:float=0.0
        self.scale_additional_unemp_benefit:float=0.0
        self.include_halftoe:bool=True
        self.porrasta_toe:bool=False
        self.porrastus500:bool=False
        self.include_ove:bool=True
        self.include_immigration:bool=True # maahanmuuttajat: osa episodeista alkaa saapumisiässä (18-64) ilman työhistoriaa
        self.include_emigration:bool=True # maastamuutto: kotitalous siirtyy tilaan 16 (ulkomailla), säilyttää vain työeläkkeen; kantaväestö voi paluumuuttaa
        self.mortplot:bool=False
        self.suojasaanto_toe58:bool=True # suojasääntö: toe-palkka ei alene 58v jälkeen

        self.unemp_limit_reemp:bool=True # työttämästä työlliseksi tn, jos hakee täitä

        # etuuksien laskentavuosi
        self.year=2018

        self.annual_gamma = 0.92 ** self.timestep

        # OVE-parametrit
        self.ove_ratio:float=0.5
        self.min_ove_age:float=61

        self.custom_ben=None # parametrized benefits module

        self.plotdebug=False # tulostetaanko rivi riviltä tiloja
        self.plottkdebug=False

    def set_annual_params(self,year: int) -> None:
        '''
        Vuosikohtaiset parametrit: inflaatio- ja palkkaindeksit, työssäoloehdon rajat, asumismenot ja lisäpäivien ikäraja.
        '''
        inflation_raw = self.rates.get_inflation()
        self.inflation = np.cumprod(inflation_raw)
        self.inflationfactor = self.inflation[year-2018]

        salaryinflation_raw = self.rates.get_wageinflation()
        self.salaryinflation=np.cumprod(salaryinflation_raw)
        self.salaryinflationfactor = self.salaryinflation[year-2018]
        if year<2023:
            self.isyysvapaa_kesto=0.25 # = 3kk
            self.aitiysvapaa_kesto=0.75 # = 9kk ml vanhempainvapaa
        else:
            self.isyysvapaa_kesto=0.25 # = 3kk
            self.aitiysvapaa_kesto=0.75 # = 9kk ml vanhempainvapaa

        if year>2024:
            self.suojasaanto_toe58 = False

        self.min_salary = 1000 * 12 * self.salaryinflationfactor

        if self.porrasta_toe:
            self.max_toe = 35/12
            if self.year < 2024:
                self.min_toewage=844*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
                self.min_halftoewage=422*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
            else:
                # 2024-: kalenterikuukausi, jona palkka >= 930 € (puolikas 465-929 €); euromäärää ei ole indeksoitu 2024-2027
                self.min_toewage=930*12
                self.min_halftoewage=465*12
                if self.year==2028: # indeksijäädytys päättyy 31.12.2027 (laki 1296/2023), KEL-indeksin ennuste 1983 -> 2023
                    self.min_toewage*=2023/1983
                    self.min_halftoewage*=2023/1983
        else:
            self.max_toe=28/12
            if self.year < 2024:
                self.min_toewage=1211*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
                self.min_halftoewage=800*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
            else:
                # 2024-: kalenterikuukausi, jona palkka >= 930 € (puolikas 465-929 €); euromäärää ei ole indeksoitu 2024-2027
                self.min_toewage=930*12
                self.min_halftoewage=465*12
                if self.year==2028: # indeksijäädytys päättyy 31.12.2027 (laki 1296/2023), KEL-indeksin ennuste 1983 -> 2023
                    self.min_toewage*=2023/1983
                    self.min_halftoewage*=2023/1983

        self.setup_unempdays_left(porrastus = self.porrasta_toe)

        self.accbasis_kht=719.0*12*self.salaryinflationfactor 
        self.accbasis_tmtuki=0 # 1413.75*12
        self.disabbasis_tmtuki=1413.75*12*self.salaryinflationfactor 
        self.min_disab_tulevaaika=17_000*self.salaryinflationfactor # vähimmäismäärä 10v ansioita että tuleva aika

        kerroin = self.inflation[year-2018]/self.inflation[2021-2018]
        self.opiskelija_asumismenot_toimeentulo=150*kerroin
        self.opiskelija_asumismenot_asumistuki=150*kerroin
        self.elakelainen_asumismenot_toimeentulo=200*kerroin
        self.elakelainen_asumismenot_asumistuki=200*kerroin
        self.muu_asumismenot_toimeentulo=290*kerroin
        self.muu_asumismenot_asumistuki=290*kerroin
        self.muu_asumismenot_lisa=120*kerroin

        #putkiika=np.array([61,61,61,61,62,63,64,100,100,100,100])
        # Lisäpäivien ikäraja syntymävuoden mukaan: 1957-60: 61, 1961-62: 62, 1963: 63, 1964: 64, 1965-: ei lisäpäiviä.
        # Taulukko vuosille 2018-2029: alin ikä, jolla vuoden Y poikkileikkauksessa voi päästä putkeen
        # (pienin a, jolle syntymävuoden Y-a ikäraja <= a).
        putkiika=np.array([61,61,61,61,62,62,62,63,63,64,64,99])

        self.initial_benefits_p() # setup initial p for benefits module

        if not self.retage70:
            self.min_tyottputki_ika=putkiika[year-2018] # vuotta. Ikä, jonka täytyttyä pääsee putkeen

    def set_retirementage(self,year: int) -> None:
        '''
        Asettaa vuoden alimman ja ylimmän vanhuuseläkeiän, lisäpäivien eläkeiän ja osittaisen varhennetun vanhuuseläkkeen iän.
        '''
        if year==2018:
            self.min_retirementage_putki=62.0
            self.min_retirementage=63.25
            self.max_retirementage=68
            self.min_ove_age=61
        elif year==2019:
            self.min_retirementage_putki=62.0
            self.min_retirementage=63.5
            self.max_retirementage=68
            self.min_ove_age=61
        elif year==2020:
            self.min_retirementage_putki=64.0
            self.min_retirementage=63.5
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2021:
            self.min_retirementage_putki=64.0
            self.min_retirementage=63.75
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2022:
            self.min_retirementage_putki=64.0
            self.min_retirementage=64.0
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2023:
            self.min_retirementage_putki=64.0
            self.min_retirementage=64.25
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2024:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.5
            self.max_retirementage=70
            self.min_ove_age=61
        elif year==2025:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.5
            self.max_retirementage=70
            self.min_ove_age=62
        elif year==2026:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.75
            self.max_retirementage=70
            self.min_ove_age=62
        elif year==2027:
            self.min_retirementage_putki=65.0
            self.min_retirementage=65
            self.max_retirementage=70
            self.min_ove_age=62
        elif year==2028: # 1963 syntyneet täyttävät 65 v; 1966 syntyneiden ove-ikärajan ennuste 62 v 1 kk (ETK) -> 62 v
            self.min_retirementage_putki=65.0
            self.min_retirementage=65
            self.max_retirementage=70
            self.min_ove_age=62
        else:
            raise NotImplementedError('retirement_age')

        if self.retage70:
            #self.elinaikakerroin = self.laske_elinaikakerroin70()*0.96344
            self.min_retirementage_putki = 70
            self.min_retirementage = 70
            self.max_retirementage = 71
            self.max_svbenefitage = self.min_retirementage
            self.max_unemploymentbenefitage = self.min_retirementage
            self.min_tyottputki_ika = 70 # poistetaan suoraan
            self.min_ove_age = 67

    def set_year(self,year: int) -> None:
        '''
        Set up year parameters
        
        :param self: class
        :param year: which year we anlalyze
        '''
        self.year=year

        self.set_retirementage(year)

        self.rates=Rates(year = self.year,silent = self.silent,max_age = self.max_age,max_retage=self.max_retirementage,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,n_empl = 18) # tilakohtaiset intensiteetit tilastotiloille 0-17; ulkomailla (16/18) ei käytä niitä
        self.set_annual_params(year)

        self.ben.set_year(year)
        self.marg=fin_benefits.Marginals(self.ben,year = self.year)

        self.group_weights = self.rates.get_group_weights()
        self.wages_spouse = Wages_v3(year = self.year,silent = self.silent,max_age = self.max_age,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,
            min_retirementage = self.min_retirementage,min_salary = self.min_salary, weights = self.group_weights)
        self.wages_main = Wages_v3(year = self.year,silent = self.silent,max_age = self.max_age,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,
            min_retirementage = self.min_retirementage,min_salary = self.min_salary, weights = self.group_weights)

        self.get_wage = self.wages_main.get_wage
        self.get_spousewage = self.wages_spouse.get_wage

        # reemployment probability
        prob_ft_3m,prob_pt_3m,_,parttime_fullemp_prob_3m,fulltime_pt_prob_3m = self.rates.get_reemp_prob_v12()

        self.unemp_reemp_ft_prob = prob_ft_3m # kolmessa kuukaudessa
        self.student_reemp_ft_prob = prob_ft_3m
        self.unemp_reemp_pt_prob = prob_pt_3m # kolmessa kuukaudessa
        self.student_reemp_pt_prob = prob_pt_3m # kolmessa kuukaudessa

        # moving from parttime work to fulltime work
        self.parttime_fullemp_prob = parttime_fullemp_prob_3m # kolmessa kuukaudessa
        self.fulltime_pt_prob = fulltime_pt_prob_3m # kolmessa kuukaudessa, onnistuu aina koodissa

        if self.year>=2025:
            self.ansiopvraha_toe = 1.0
        else:
            self.ansiopvraha_toe = 0.5

        if self.year==2018:
            self.elinaikakerroin=0.96102
        elif self.year==2019:
            self.elinaikakerroin=0.95722
        elif self.year==2020:
            self.elinaikakerroin=0.95404
        elif self.year==2021:
            self.elinaikakerroin=0.94984
        elif self.year==2022:
            self.elinaikakerroin=0.94659
        elif self.year==2023:
            self.elinaikakerroin=0.94419
        elif self.year==2024:
            self.elinaikakerroin=0.94692
        elif self.year==2025:
            self.elinaikakerroin=0.94392 # tämä on paljon suurempi, jos eläkeikä > oletus
        elif self.year==2026:
            self.elinaikakerroin=0.94643 # vahvistettu 2026
        elif self.year==2027:
            self.elinaikakerroin=0.94453 # vahvistettu 2027 (ETK/STM)
        elif self.year==2028:
            self.elinaikakerroin=0.945 # ETK:n ennuste 6.11.2026, päivitä vahvistettuun
        else:
            print('unknown year',self.year)

        if self.retage70 and self.eak70:
            self.elinaikakerroin = self.laske_elinaikakerroin70()*self.elinaikakerroin

        self.disability_intensity,self.svpaivaraha_disabilityrate,self.svpaivaraha_short3m = self.rates.get_eff_disab_rate_v11(
            sv_factor_63_65=self.sv_onset_factor_63_65,shift_half=True,tk_factor=self.tk_factor)
        self.pinkslip_intensity = self.rates.get_pinkslip_rate_v12(self.max_retirementage)*self.timestep # skaalataan vuosi timestep:eiksi
        self.birth_intensity = self.rates.get_birth_rate_v11(symmetric=False)
        self.mort_intensity = self.rates.get_mort_rate_v12(self.year) #get_mort_rate()
        self.student_inrate,self.student_outrate = self.rates.get_student_rate_v12() # myös armeijassa olevat tässä
        self.outsider_inrate,self.outsider_outrate = self.rates.get_outsider_rate_v12(self.max_retirementage,R70=self.retage70)
        # Datan outsider-osuuden pudotus eläkeiässä on eläköitymistä. Mallissa työvoiman ulkopuoliset jäävät eläkkeelle
        # stay_outsider:ssa alimmassa eläkeiässä, joten eläköitymisvirtaa ei käytetä poistumisintensiteettinä: muuten
        # jakso katkeaa ennen eläkeikää ja henkilö siirtyy työttömäksi tai töihin.
        ra = int(np.floor(self.min_retirementage))
        self.outsider_outrate[ra-1:,:] = self.outsider_outrate[ra-2,:]
        # parisuhteessa olevien osuus iän mukaan: miesten naimaton/parisuhde-kertoimen normitus (comp_time_to_outsider)
        self.partnered_share = self.rates.get_partnered_share_by_age_v12()
        self.divorce_rate = self.rates.get_divorce_rate()
        self.marriage_rate, self.marriage_matrix, self.spouse_draw = self.rates.get_marriage_rate_v12(prefnoise_beta=self.marriage_prefnoise_beta,prefnoise_std=self.preferencenoise_men_ini_std)
        # koulutusryhmien painot ja puolisokandidaatin ryhmä taustan mukaan; ilman muuttoliikettä kaikilla samat
        # (pariutumisintensiteetit marriage_matrix on kalibroitu koko väestön painoilla)
        if self.include_immigration or self.include_emigration:
            gw_nat,gw_ulk = self.rates.get_group_weights_by_background_v12()
            self.group_weights_by_background = {False: gw_nat, True: gw_ulk}
            self.spouse_draw_by_background = {False: self.rates.get_spouse_draw(gw_nat[0],gw_nat[1]),
                                              True: self.rates.get_spouse_draw(gw_ulk[0],gw_ulk[1])}
        else:
            self.group_weights_by_background = {False: self.group_weights, True: self.group_weights}
            self.spouse_draw_by_background = {False: self.spouse_draw, True: self.spouse_draw}
        if self.include_emigration:
            # maahan-, maasta- ja paluumuutto kalibroitu niin, että ulkomaalaistaustaisten osuus iän mukaan vastaa simulointivuotta
            mig = self.rates.get_migration_v12()
            self.immigration_share = mig['immigration_share']
            self.immigration_ages,self.immigration_probs = mig['arrival_ages'],mig['arrival_probs']
            self.immigrant18_share = mig['immigrant18_share']
            self.mixed_couple_share = mig['mixed_couple_share']
            self.emigration_rate_native = mig['emigration_native']
            self.emigration_rate_immigrant = mig['emigration_immigrant']
            self.return_rate = mig['return_rate']
            self.migration_calibration = mig
        else:
            # ilman maastamuuttoa nettomaahanmuutto (joka sisältää jo maastamuuton)
            self.immigration_share, self.immigration_ages, self.immigration_probs = self.rates.get_immigration_v12(gross=False)
            self.immigrant18_share = 0.0
            self.mixed_couple_share = 0.0

        self.npv_pension,self.npv_gamma,self.npv_jgamma = self.comp_npv()
        self.initial_weights = self.rates.get_initial_weights_v12()

        self.states.update_state_encoding(self.min_age,self.max_age,self.min_retirementage,self.min_ove_age,self.timestep)
        self.log_utility_params()

    def comp_npv(self):
        '''
        lasketaan montako timestep:iä (diskontattuna) max_age:n jälkeen henkilä on vanhuuseläkkeellä
        hyvin yksinkertainen toteutus. Tulos on odotettu lukumäärä timestep:jä

        npv_pension[k] = sum_{j<k} elakeindeksi^j   (indeksoitu, ei diskontattu; tilastoihin)
        npv_gamma[k]   = sum_{j<k} gamma^j
        npv_jgamma[k]  = sum_{j<k} j*gamma^j

        Loppupalkkio log-hyödyllä: eläke j askeleen päästä on c*elakeindeksi^j, joten
        u_j = u_0 + j*log(elakeindeksi)/log_utility_scale (log_utility skaalaa /log_utility_scale). Diskontattu summa on
        u_0*npv_gamma[k] + terminal_index_shift*npv_jgamma[k].
        '''
        maxk=int(100/self.timestep)
        npv_pension=np.zeros(maxk+1)
        npv_gamma=np.zeros(maxk+1)
        npv_jgamma=np.zeros(maxk+1)

        cpsum_pension = 0.0
        for k in range(0,maxk):
            cpsum_pension = 1 + self.elakeindeksi*cpsum_pension
            npv_pension[k+1] = cpsum_pension
            npv_gamma[k+1] = npv_gamma[k] + self.gamma**k
            npv_jgamma[k+1] = npv_jgamma[k] + k*self.gamma**k

        # log_utility palauttaa (log(tulo)+kappa)/log_utility_scale, joten indeksin vaikutus hyötyyn per askel on log(elakeindeksi)/log_utility_scale
        self.terminal_index_shift = math.log(self.elakeindeksi)/self.log_utility_scale

        if self.plotdebug:
            print('npv_pension:',npv_pension)

        return npv_pension,npv_gamma,npv_jgamma

    def terminal_pension_utility(self,u0: float,life_left: float):
        '''
        Loppuelämän diskontattu hyöty max_age:ssa, kun eläke indeksoidaan elakeindeksillä.
        u0 on log_utility nykyisellä eläkkeellä.
        '''
        k = round(life_left/self.timestep)
        return u0*self.npv_gamma[k] + self.terminal_index_shift*self.npv_jgamma[k], k

    def comp_time_until_v2(self,age: float,intensity,max_age: float=50,initial: bool=False,min_time: float=0.0) -> float:

        '''
        simuloidaan jokaiselle erikseen kauanko aikaa eventiin on. hyvin yksinkertainen toteutus. Tulos on vuosina.
        min_age:n jälkeen henkilöllä on.

        tässä oletetaan, että eventti voi sattua vain kerran. lasketaan aika siihen.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        docont = True
        sattuma = self.np_random.random()
        x = age #+ self.timestep
        b = intensity[int(np.floor(x))]
        if sattuma > b:
            while docont and x < max_age:
                if sattuma <= b:
                    docont = False
                    break

                x += self.timestep
                b += (1-b)*intensity[int(np.floor(x))]

            if docont:
                x = 100

        if initial:
            ret = x-age
        else:
            ret = max(min_time,x-age)

        return ret

    def comp_life_left(self,g: int,age: float) -> float:
        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.
        '''

        ret = self.comp_time_until_v2(age,self.mort_intensity[:,g],max_age=120,initial=False,min_time=0.0)
        if self.plotdebug:
            print(f'For age {age} group {g} comp_life_left x: {ret}')
        return ret

    def comp_until_disab(self,g: int,age: float,state: int=1) -> float:

        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        if state != 3:
            time = self.comp_time_until_v2(age,self.disability_intensity[:,g,state],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            time = 100

        if self.plotdebug and True:
            print(f'For age {age} group {g} comp_until_disab x: {time}')

        return time

    def comp_until_birth(self,g: int,age: float,children: int,initial: bool=False) -> float:

        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        kerroin = np.array([1.0,4.0,1.5,2.0,2.0,2.0,2.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0])/1.2 # max 15 children
        ret = self.comp_time_until_v2(age,kerroin[min(15,children)] * self.birth_intensity[:,g],max_age=50,initial=initial,min_time=1.0)
        if self.plotdebug and True:
            print(f'For age {age} and group {g} comp_until_birth x: {ret}')

        return ret

    def laske_elinaikakerroin(self,age: int) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        '''
        Elinaikakerroin vuoden 2024 kuolleisuudella (62 v elinaikaodote 2 %:n diskonttokorolla suhteessa vuoden 2009 tasoon).
        '''
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        l62 = 1.0
        lx = 1.0
        sum = 0
        for age in range(62,101):
            lxp1 = (1-kuolleisuus_2024[age]/1000)*lx
            Lx = (lx+lxp1)/2
            d = 1.02**(-(age-62+0.5)) * Lx / l62
            lx = lxp1
            sum += d

        EAL2009 = 16.778288
        EAK = EAL2009 / sum

        return EAK

    def laske_EAL(self,comp_age: int) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        '''
        Diskontattu (2 %) elinaikaodote iästä comp_age alkaen vuoden 2024 kuolleisuudella.
        '''
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        l65 = 1.0
        lx = 1.0
        sum = 0
        for age in range(comp_age,101):
            lxp1 = (1-kuolleisuus_2024[age]/1000)*lx
            Lx = (lx+lxp1)/2
            d = 1.02**(-(age-comp_age+0.5)) * Lx / l65
            lx = lxp1
            sum += d

        return sum

    def laske_elinaikakerroin70(self) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        '''
        Elinaikakerroin skenaariossa, jossa eläkeikä on 70 v: EAL(65)/EAL(70).
        '''
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        EAK = self.laske_EAL(65) / self.laske_EAL(70)

        return EAK

    def test_birth(self,reps: int=1000,scale=1.0):
        '''
        Testi: simuloi syntyvyysintensiteetillä (kerrottuna scale:lla) syntyneiden määrät ryhmittäin ja tulostaa ne.
        '''
        npv0=np.zeros(self.n_groups)

        orig = self.birth_intensity.copy()
        self.birth_intensity = orig * scale

        startage = self.min_age
        min_age = 18
        max_age = 50
        syntyneita_basic = np.zeros(self.n_groups)
        for g in range(self.n_groups):
            num = int(np.ceil(max_age-min_age+2)/self.timestep)
            sattuma = self.np_random.uniform(0,1,size=(reps,num))
            for r in range(reps):
                i = 0
                for x in np.arange(min_age,max_age,self.timestep):
                    i = i+1
                    if sattuma[r,i] <= self.birth_intensity[int(np.floor(x)),g]:
                        syntyneita_basic[g] += 1

        syntyneita_v2 = np.zeros(self.n_groups)
        for g in range(self.n_groups):
            for r in range(reps):
                time_to = self.comp_until_birth(g,startage,0,initial=False)
                age = startage
                while age + time_to < max_age:
                    syntyneita_v2[g] += 1
                    age = age + time_to
                    time_to = self.comp_until_birth(g,age,0,initial=False)

        self.birth_intensity = orig.copy()

        if self.plotdebug:
            print('syntyneita_basic',syntyneita_basic,syntyneita_basic/reps)
            print('syntyneita_v2',syntyneita_v2,syntyneita_v2/reps)
            print('ratio syntyneita_v2/syntyneita_basic',syntyneita_v2/syntyneita_basic)


    def comp_time_to_marriage(self, puoliso: int,age: float,g: int, p_g: int,main_prefnoise: float) -> Tuple[float,float]:
        '''
        Päivitä puolison/potentiaalisen puolison tila
        Päivitä avioliitto/avoliitto
        '''
        if puoliso>0:
            x_d = self.comp_time_until_v2(age,self.divorce_rate[:],max_age=100,initial=False,min_time=0.0)
            if self.plotdebug and True:
                print(f'For age {age} and group {g} time_to_divorce x: {x_d}')
            x_m = 100
        else:
            # suurempi työn mieluisuus (prefnoise) -> pienempi naimisiinmenon intensiteetti
            scale = math.exp(+self.marriage_prefnoise_beta*main_prefnoise)
            intensity = np.minimum(1.0,self.marriage_matrix[:,g,p_g-3]*scale)
            x_m = self.comp_time_until_v2(age,intensity,max_age=100,initial=False,min_time=0.0)
            if self.plotdebug and True:
                print(f'For age {age} and group {g} time_to_marriage d_m: {x_m}')
            x_d = 100

        return x_m,x_d

    def comp_time_to_study(self,state: int,age: float,group: int) -> float:
        '''
        Päivitä puolison/potentiaalisen puolison tila
        Päivitä avioliitto/avoliitto
        '''

        if state == 12: # opiskelija
            x_m = self.comp_time_until_v2(age,self.student_outrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            x_m = self.comp_time_until_v2(age,self.student_inrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)

        if self.plotdebug and True:
            print(f'For age {age} time_to_student x_m: {x_m}')

        return x_m

    def comp_time_to_outsider(self,state: int,age: float,group: int,puoliso: bool,prefnoise: float=None) -> float:
        '''
        Päivitä aika outsideriksi/pois outsideristä

        prefnoise: henkilön prefnoise; pakollinen muille kuin outsider-tilalle (11)
        '''

        if group<3:
            # naimattomat miehet siirtyvät työvoiman ulkopuolelle 3 kertaa useammin kuin parisuhteessa olevat.
            # Kertoimet normitetaan iän parisuhdeosuudella s niin, että miesten keskimääräinen intensiteetti vastaa
            # outsider_inrate:a: (1-s)*1.5/(1.5-s) + s*0.5/(1.5-s) = 1
            s = self.partnered_share[min(max(int(age),0),len(self.partnered_share)-1)]
            if puoliso:
                scale = 0.5/(1.5-s)
            else:
                scale = 1.5/(1.5-s)
        else:
            scale = 1.0

        if state == 11: # outsider
            x_m = self.comp_time_until_v2(age,self.outsider_outrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            if prefnoise is None:
                raise ValueError('comp_time_to_outsider: prefnoise puuttuu')
            # suurempi prefnoise -> pienempi siirtymäintensiteetti työvoiman ulkopuolelle
            scale *= math.exp(-self.outsider_prefnoise_beta*prefnoise)
            intensity = np.minimum(1.0,scale * self.outsider_inrate[:,group])
            x_m = self.comp_time_until_v2(age,intensity,max_age=self.max_age,initial=False,min_time=0.0)

        if self.plotdebug and True:
            print(f'For age {age} time_to_outsider x_m: {x_m}')

        return x_m

    def setup_children(self,p : dict,puoliso: int,employment_state: int,spouse_empstate: int,
                    children_under3: int,children_under7: int,children_under18: int,lapsikorotus_lapsia: int) -> None:
        # tässä ei alku+, koska lapset yhteisiä
        '''
        Asettaa etuuslaskennan sanakirjaan lasten määrät ja päivähoidossa olevat lapset vanhempien tilojen mukaan.
        '''
        if puoliso>0:
            p['lapsia'] = children_under18
            p['lapsia_paivahoidossa'] = children_under7
            p['lapsia_alle_kouluikaisia'] = children_under7
            p['lapsia_alle_3v'] = children_under3
            p['lapsia_kotihoidontuella'] = 0
            p['lapsikorotus_lapsia'] = lapsikorotus_lapsia

            if employment_state in {5} or spouse_empstate in {5}: # äitiysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state==6 or spouse_empstate==6: # isyysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state in {0,4,13} or spouse_empstate in {0,4,13}:
                p['lapsia_paivahoidossa'] = 0 # oletus on että hoitaa itse
            elif employment_state==7 or spouse_empstate==7: # hoitovapaa
                p['lapsia_paivahoidossa'] = 0
                p['lapsia_kotihoidontuella'] = children_under7

            if employment_state==10 or spouse_empstate==10:
                p['osaaikainen_paivahoito'] = 1 # 1 # lisää tähän tsekki että osa-aikatila on 0 tai 1 mutta ei 2
            else:
                p['osaaikainen_paivahoito'] = 0

            p['saa_elatustukea'] = 0
        else:
            p['lapsia'] = children_under18
            p['lapsia_paivahoidossa'] = children_under7
            p['lapsia_alle_kouluikaisia'] = children_under7
            p['lapsia_alle_3v'] = children_under3
            p['lapsia_kotihoidontuella'] = 0
            p['lapsikorotus_lapsia'] = lapsikorotus_lapsia

            if employment_state in {5}: # äitiysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state==6: # isyysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state in {0,4,13}:
                p['lapsia_paivahoidossa'] = 0 # oletus on että hoitaa itse
            elif employment_state==7: # hoitovapaa
                p['lapsia_paivahoidossa'] = 0
                p['lapsia_kotihoidontuella'] = children_under7

            if employment_state==10:
                p['osaaikainen_paivahoito'] = 1
            else:
                p['osaaikainen_paivahoito'] = 0

            if children_under18>0:
                p['saa_elatustukea'] = 1 # vain yksinhuoltaja
            else:
                p['saa_elatustukea'] = 0

    def initial_benefits_p(self):
        '''
        Etuuslaskennan perussanakirja: vuosikohtaiset asetukset (suojaosat, lapsikorotukset, kuntaryhmä).
        '''
        p={}

        p['veromalli'] = 0
        p['kuntaryhma'] = 3
        p['lapsia_kotihoidontuella'] = 0

        if self.year>=2024:
            p['tyottomyysturva_suojaosa_taso']=0
            p['ansiopvrahan_suojaosa']=0
            p['ansiopvraha_lapsikorotus']=0
        elif self.year==2020:
            p['ansiopvrahan_suojaosa'] = 1
            p['ansiopvraha_lapsikorotus'] = 1
            p['tyottomyysturva_suojaosa_taso'] = 500
        else:
            p['ansiopvrahan_suojaosa'] = 1
            p['ansiopvraha_lapsikorotus'] = 1
            p['tyottomyysturva_suojaosa_taso'] = 300

        self.initial_p = p

    def ansiopaivaraha_jaksokertoimet(self,kesto_alussa: float) -> Tuple[float,float]:
        '''
        Ansiopäivärahan porrastus- ja omavastuukerroin neljännekselle, jonka alussa päivärahaa on maksettu
        kesto_alussa päivää (p['tyottomyyden_kesto']).

        Porrastus (TTL, 2.9.2024 alkaen): 40 päivän jälkeen 80 %, 170 päivän jälkeen 75 % ansiopäivärahasta.
        Neljänneksen kerroin on päivillä painotettu keskiarvo, jotta porras ei osu koko neljännekselle kerralla.
        Omavastuuaika: 7 päivää kerran enimmäisajan alussa, eli neljänneksellä, jonka alussa kesto on 0.
        Palauttaa (ansiokerroin tai None ennen vuotta 2024, omavastuukerroin).
        '''
        D = 21.5*12*self.timestep # maksupäiviä neljänneksellä
        if kesto_alussa < 0: # karenssineljännes ennen ensimmäistä maksettua neljännestä
            return None,1.0
        omavastuu = 1.0 - self.omavastuuaika/D if kesto_alussa < 1e-6 else 1.0
        if self.year < 2024:
            return None,omavastuu
        a,b = kesto_alussa,kesto_alussa+D
        n100 = max(0.0,min(b,40.0)-a)
        n80 = max(0.0,min(b,170.0)-max(a,40.0))
        n75 = max(0.0,b-max(a,170.0))
        return (n100+0.8*n80+0.75*n75)/D,omavastuu

    def karenssi_tt_vahennys(self,karenssia_jaljella: float,time_in_state: float) -> float:
        '''
        Toimeentulotuen perusosan alennus karenssin ajalta (1.2.2026 alkaen): 20 % ensimmäiseltä
        kuukaudelta ja 40 % seuraavilta, jos karenssi jatkuu yli kuukauden. Alennus lasketaan
        neljänneksen keskiarvona ja pyöristetään fin_benefitsin portaisiin (toimeentulotuki_vahennys:
        >0 -> 20 %, >30 -> 40 %). Huom. fin_benefits alentaa koko toimeentulotukea eikä vain perusosaa.
        '''
        if karenssia_jaljella <= 0 or self.year < self.toimeentulotuki_karenssialennus_alkaen:
            return 0
        kk = min(3,math.ceil(karenssia_jaljella*12-1e-6)) # alennettavat kuukaudet tällä neljänneksellä
        if time_in_state <= self.timestep+1e-6: # karenssi alkoi tällä neljänneksellä
            keskim = (20*min(1,kk) + 40*max(0,kk-1))/3
        else:
            keskim = 40*kk/3
        if keskim <= 0:
            return 0
        return 40 if keskim > 30 else 20

    def setup_benefits(self,wage: float,benefitbasis: float,kansanelake: float,tyoelake: float,employment_state: int,pt_state: int,
                    time_in_state: float,age: float,used_unemp_benefit: float,children_under3: int,children_under7: int,children_under18: int,puoliso: int=0,
                    irtisanottu: int= 0,karenssia_jaljella: float= 0,p2: Optional[dict] = None,alku='omat_',puolisoalku='puoliso_') -> dict:
        '''
        Täyttää yhden henkilön (alku = '' tai 'puoliso_') etuuslaskennan syötteet työmarkkinatilan mukaan:
        palkka, etuuden peruste, eläkkeet, työttömyysturva, karenssi ja vapaat.
        '''
        if p2 is not None:
            p = p2.copy()
        else:
            p = self.initial_p.copy()

        p[alku+'perustulo'] = 0 # ei perustuloa tässä mallissa
        p[alku+'saa_elatustukea'] = 0
        p[alku+'opiskelija'] = 0
        p[alku+'elakkeella'] = 0
        p[alku+'toimeentulotuki_vahennys'] = 0
        p[alku+'ika'] = age
        p[alku+'tyoton'] = 0
        p[alku+'peruspaivarahalla'] = 0
        p[alku+'saa_ansiopaivarahaa'] = 0
        p[alku+'vakiintunutpalkka'] = 0

        p[alku+'tyottomyyden_kesto'] = 0
        p[alku+'ansiokerroin'] = None # None: benefits laskee porrastuksen kestosta
        p[alku+'isyysvapaalla'] = 0
        p[alku+'aitiysvapaalla'] = 0
        p[alku+'kotihoidontuella'] = 0
        p[alku+'tyoelake'] = 0
        p[alku+'tyokyvyttomyyselake'] = 0
        p[alku+'osittainenvanhuuselake'] = 0
        p[alku+'vanhuuselake'] = 0
        p[alku+'kansanelake'] = 0
        p[alku+'elake_maksussa'] = 0
        p[alku+'elakkeella'] = 0
        p[alku+'sairauspaivarahalla'] = 0
        p[alku+'disabled'] = 0
        p[alku+'tyoaika'] = 0

        if employment_state==15:
            p[alku+'alive'] = 0
        else:
            p[alku+'alive'] = 1

        if employment_state==1:
            p[alku+'tyoton'] = 0 # voisi olla työtön siinä mielessä, että oikeutettu soviteltuun päivärahaan
            p[alku+'t'] = wage/12
            p[alku+'vakiintunutpalkka'] = wage/12
            p[alku+'saa_ansiopaivarahaa'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 32
            elif pt_state==1:
                p[alku+'tyoaika'] = 40
            else:
                p[alku+'tyoaika'] = 48
        elif employment_state==0: # työtön, ansiopäivärahalla
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'saa_ansiopaivarahaa'] = 1
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)
                p[alku+'ansiokerroin'],p[alku+'omavastuukerroin'] = self.ansiopaivaraha_jaksokertoimet(p[alku+'tyottomyyden_kesto'])

                if karenssia_jaljella>0:
                    #p[alku+'saa_ansiopaivarahaa'] = 0
                    p[alku+'omavastuukerroin'] *= max(0,1.0 - karenssia_jaljella/self.timestep)
                    if irtisanottu<1: # toimeentulotuen alennus vain eroamisen karenssista
                        p[alku+'toimeentulotuki_vahennys'] = max(p[alku+'toimeentulotuki_vahennys'],self.karenssi_tt_vahennys(min(karenssia_jaljella,self.karenssi_kesto),time_in_state))
                    #p[alku+'tyoton'] = 0

                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==13: # työmarkkinatuki
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'peruspaivarahalla'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                if age<25:
                    p[alku+'toimeentulotuki_vahennys'] = 0.2 # kertakieltäytyminen
                else:
                    p[alku+'toimeentulotuki_vahennys'] = 0

                if karenssia_jaljella>0: # korvaukseton määräaika ja odotusaika myös työmarkkinatuelle (myös irtisanotulle)
                    p[alku+'omavastuukerroin'] = max(0,1.0 - karenssia_jaljella/self.timestep)
                    if irtisanottu<1: # toimeentulotuen alennus vain eroamisen karenssista, ei odotusajasta
                        p[alku+'toimeentulotuki_vahennys'] = max(p[alku+'toimeentulotuki_vahennys'],self.karenssi_tt_vahennys(min(karenssia_jaljella,self.karenssi_kesto),time_in_state))
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==3: # tk
            p[alku+'t'] = 0
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12 # tk
            if age<self.min_retirementage:
                p[alku+'tyokyvyttomyyselake'] = tyoelake/12 
            else:
                p[alku+'vanhuuselake'] = tyoelake/12 
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'disabled'] = 1
        elif employment_state==4: # työttömyysputki
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'saa_ansiopaivarahaa'] = 1
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)
                p[alku+'ansiokerroin'],p[alku+'omavastuukerroin'] = self.ansiopaivaraha_jaksokertoimet(p[alku+'tyottomyyden_kesto'])
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state in {5}: # vanhempainvapaa, äidit (ilman työsuhdetta wage = 0, ks. get_paid_wage)
            p[alku+'aitiysvapaalla'] = 1
            p[alku+'aitiysvapaa_kesto'] = time_in_state
            if time_in_state<=0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
            else:
                p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'saa_ansiopaivarahaa'] = 1
        elif employment_state==6: # ansiosidonnainen vanhempainvapaa, isät
            p[alku+'isyysvapaalla'] = 1
            p[alku+'isyysvapaa_kesto'] = time_in_state
            if time_in_state<=0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
            else:
                p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'saa_ansiopaivarahaa'] = 1
        elif employment_state==7: # hoitovapaa
            p[alku+'kotihoidontuella'] = 1
            p[alku+'kotihoidontuki_kesto'] = time_in_state
            p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==2: # vanhuuseläke
            if age >= self.min_retirementage-1:
                p[alku+'t'] = 0
                p[alku+'elakkeella'] = 1
                p[alku+'tyoelake'] = tyoelake/12
                p[alku+'kansanelake'] = kansanelake/12
                p[alku+'vanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'t'] = 0
                p[alku+'elakkeella'] = 0
                p[alku+'tyoelake'] = 0
                p[alku+'vanhuuselake'] = 0
        elif employment_state==8: # ve+osatyö
            p[alku+'t'] = wage/12
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'vanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 8
            elif pt_state==1:
                p[alku+'tyoaika'] = 16
            else:
                p[alku+'tyoaika'] = 24
        elif employment_state==9: # ve+työ
            p[alku+'t'] = wage/12
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'vanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 32
            elif pt_state==1:
                p[alku+'tyoaika'] = 40
            else:
                p[alku+'tyoaika'] = 48
        elif employment_state==10: # osa-aikatyö
            p[alku+'t'] = wage/12
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 8
            elif pt_state==1:
                p[alku+'tyoaika'] = 16
            else:
                p[alku+'tyoaika'] = 24
        elif employment_state==11: # työelämän ulkopuolella
            p[alku+'toimeentulotuki_vahennys'] = 0 # oletetaan että ei kieltäytynyt työstä
            p[alku+'t'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==12: # opiskelija
            p[alku+'opiskelija'] = 1
            p[alku+'t'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state in {14}: # sv-päiväraha (ilman työsuhdetta wage = 0, ks. get_paid_wage)
            if time_in_state<0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'sairauspaivarahalla'] = 1
            else:
                p[alku+'t'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'sairauspaivarahalla'] = 1
        elif employment_state==15: # kuollut
            p[alku+'t'] = 0
        else:
            print('Unknown employment_state ',employment_state)

        p[alku+'elake_maksussa'] = p[alku+'tyoelake']+p[alku+'kansanelake']

        if puoliso>0 and employment_state!=15:
            p['aikuisia'] = 2
        elif alku != puolisoalku:
            p['aikuisia'] = 1
            p[puolisoalku+'opiskelija'] = 0
            p[puolisoalku+'peruspaivarahalla'] = 0
            p[puolisoalku+'elakkeella'] = 0
            p[puolisoalku+'toimeentulotuki_vahennys'] = 0
            p[puolisoalku+'ika'] = age
            p[puolisoalku+'tyoton'] = 0
            p[puolisoalku+'saa_ansiopaivarahaa'] = 0
            p[puolisoalku+'vakiintunutpalkka'] = 0
            p[puolisoalku+'tyottomyyden_kesto'] = 0
            p[puolisoalku+'isyysvapaalla'] = 0
            p[puolisoalku+'aitiysvapaalla'] = 0
            p[puolisoalku+'kotihoidontuella'] = 0
            p[puolisoalku+'tyoelake'] = 0
            p[puolisoalku+'tyokyvyttomyyselake'] = 0
            p[puolisoalku+'osittainenvanhuuselake'] = 0
            p[puolisoalku+'vanhuuselake'] = 0
            p[puolisoalku+'kansanelake'] = 0
            p[puolisoalku+'elakkeella'] = 0
            p[puolisoalku+'sairauspaivarahalla'] = 0
            p[puolisoalku+'disabled'] = 0
            p[puolisoalku+'t'] = 0

        return p

    def setup_asumismenot(self,employment_state: int,puoliso: int,spouse_empstate: int,children_under18: int,p : dict) -> None:
        '''
        Asumismenot toimeentulotukea ja asumistukea varten tilojen, puolisoiden ja lasten mukaan.
        '''
        puolisokerroin=0.75
        if employment_state==12: # opiskelija
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.opiskelija_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.opiskelija_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in {2,3,8,9}:
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.opiskelija_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.opiskelija_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa

        elif employment_state in {2,3,8,9}: # eläkeläinen
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.elakelainen_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.elakelainen_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in {2,3,8,9}:
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.elakelainen_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.elakelainen_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa
        elif employment_state==15:
            p['asumismenot_toimeentulo'] = 0
            p['asumismenot_asumistuki'] = 0
        else: # muu
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.muu_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.muu_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in {2,3,8,9}:
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.muu_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.muu_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa

    def setup_contrafactual(self,empstate: int,wage: float,pot_wage: float,unempwage_basis: float,jasen: int,unempwage: float): #,ptact: int):
        '''
        setup contrafactual state
        returns empstate0, empstate1, empwage0, empwage1, benefitbasis0, benefitbasis1
        '''
        if empstate in {0,4}:
            return empstate,1,0,pot_wage,max(unempwage,unempwage_basis),0
        elif empstate in {5,6,7,11,12,13,14}:
            return empstate,1,0,pot_wage,max(unempwage,unempwage_basis),0
        elif empstate in {1,10}:
            if jasen:
                return 0,empstate,0,wage,max(unempwage,unempwage_basis),0
            else:
                return 13,empstate,0,wage,0,0
        elif empstate in {3,2}:
            return empstate,empstate,0,0,0,0
        elif empstate in {8,9}:
            return 2,empstate,0,wage,0,0
        else:
            return 15,15,0,0,0,0

    def setup_couples(self,age: float,wage: float,benefitbasis: float,main_kansanelake: float,main_tyoelake: float,
            main_employment_state: int,main_pt_state: int,main_time_in_state: float,main_used_unemp_benefit: float,
            children_under3: int,children_under7: int,children_under18: int,main_irtisanottu: int,karenssia_jaljella: float,
            spouse_wage: float,spouse_benefitbasis: float,spouse_kansanelake: float,puoliso_tyoelake: float,
            spouse_empstate: int,spouse_pt_state: int,spouse_time_in_state: float,puoliso_used_unemp_benefit: float,
            puoliso_irtisanottu: int,puoliso_karenssia_jaljella: float):

        '''
        Etuuslaskennan syötteet pariskunnalle: molempien henkilöiden tiedot, yhteiset asumismenot ja lapset.
        '''
        p = self.setup_benefits(wage,benefitbasis,main_kansanelake,main_tyoelake,main_employment_state,main_pt_state,main_time_in_state,age,main_used_unemp_benefit,
            children_under3,children_under7,children_under18,puoliso=1,
            irtisanottu=main_irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')

        p = self.setup_benefits(spouse_wage,spouse_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,age,puoliso_used_unemp_benefit,
                  children_under3,children_under7,children_under18,puoliso=1,
                  irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,
                  alku='puoliso_',p2=p)
        
        p['toimeentulotuki_vahennys'] = max(p['toimeentulotuki_vahennys'],p['puoliso_toimeentulotuki_vahennys'])    

        self.setup_asumismenot(main_employment_state,1,spouse_empstate,children_under18,p)
        self.setup_children(p,1,main_employment_state,spouse_empstate,children_under3,children_under7,children_under18,children_under18)
        p['aikuisia'] = 2

        return p

    def comp_benefits(self,wage: float,benefitbasis: float,main_kansanelake: float,tyoelake: float,employment_state: int,pt_state: int,
                    time_in_state: float,children_under3: int,children_under7: int,children_under18: int,ika: float,
                    puoliso: int,spouse_empstate: int,spouse_pt_state: int,spouse_wage: float,spouse_kansanelake: float,puoliso_tyoelake: float,
                    puoliso_benefitbasis: float,spouse_time_in_state: float,
                    used_unemp_benefit: float, puoliso_used_unemp_benefit: float,
                    g: int,p_g: int,
                    irtisanottu: int = 0,puoliso_irtisanottu: int = 0,karenssia_jaljella: float = 0,
                    puoliso_karenssia_jaljella: float = 0, ove: bool = False,debug: bool = False,
                    potential_wage: float = 0,potential_spouse_wage: float = 0,unempwage_basis: float = 0,
                    puoliso_unempwage_basis: float = 0, kassanjasen: bool =False,unempwage: float = 0,puoliso_unempwage: float = 0):
        '''
        Kutsuu fin_benefits-modulia, jonka avulla lasketaan etuudet ja huomioidaan verotus
        Laske etuuksien arvo, kun
            wage on palkka
            benefitbasis on etuuksien perusteena oleva ansio
            pension on maksettavan eläkkeen määrä
            employment_state on töissä olo (0)/työttämyys (1)/eläkkeellä olo (2) jne.
            time_in_state on kesto tilassa
            ika on henkilän ikä
        '''

        if puoliso>0 and not (employment_state==15 or spouse_empstate==15): # pariskunta
            p = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                    children_under3,children_under7,children_under18,irtisanottu,karenssia_jaljella,
                    spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                    puoliso_irtisanottu,puoliso_karenssia_jaljella)

            netto,benefitq = self.ben.laske_tulot_v3(p,include_takuuelake = self.include_takuuelake,omatalku='',puolisoalku='puoliso_',
                split_costs=True,set_equal=True,add_kansanelake=False) # kansaneläke already included
            benefitq['netto'] = netto
            netto=netto*12

            if self.include_emtr:
                emtr_tilat={0,1,4,5,6,7,8,9,10,11,12,13,14}
                if employment_state in emtr_tilat:
                    printtaa=True

                    e0,e1,w0,w1,ow0,ow1 = self.setup_contrafactual(employment_state,wage,potential_wage,unempwage_basis,kassanjasen,unempwage)

                    p0 = self.setup_couples(ika,w0,ow0,main_kansanelake,tyoelake,e0,pt_state,0,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    p1 = self.setup_couples(ika,w1,ow1,main_kansanelake,tyoelake,e1,pt_state,0,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    _,_,tvax = self.marg.comp_emtr(p0,p1,w1,dt=1200)
                    _,effx,_ = self.marg.comp_emtr(p,p,wage,dt=1200)
                    benefitq['omat_emtr'] = effx
                    benefitq['omat_tva'] = tvax
                    if w1<1.0 or w1<w0+1.0:
                        print('co omat',employment_state,w0,w1)
                        self.render(render_puoliso=False,render_omat=True)
                    if tvax<1.0:
                        print('co omat tvax',employment_state,w0,w1,tvax)
                        self.render(render_puoliso=False,render_omat=True)
                else:
                    benefitq['omat_emtr'] = np.nan
                    benefitq['omat_tva'] = np.nan

                if spouse_empstate in emtr_tilat:
                    printtaa=True
                    pe0,pe1,pw0,pw1,pow0,pow1 = self.setup_contrafactual(spouse_empstate,spouse_wage,potential_spouse_wage,puoliso_unempwage_basis,kassanjasen,puoliso_unempwage)
                    if pw1<1.0 or pw1<pw0+1.0:
                        print('co puoliso',spouse_empstate,pw0,pw1,ika,spouse_wage)
                        self.render(render_puoliso=True,render_omat=False)
                    pp0 = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            pw0,pow0,spouse_kansanelake,puoliso_tyoelake,pe0,spouse_pt_state,0,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    pp1 = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            pw1,pow1,spouse_kansanelake,puoliso_tyoelake,pe1,spouse_pt_state,0,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    nettox2,_,tvax2 = self.marg.comp_emtr(pp0,pp1,pw1,dt=1200,alku='puoliso_')
                    _,effx2,_ = self.marg.comp_emtr(p,p,spouse_wage,dt=1200,alku='puoliso_')
                    if tvax2<1.0:
                        print('puoliso tvax',spouse_empstate,pw0,pw1,tvax2)
                        self.render(render_puoliso=True,render_omat=False)
                    benefitq['puoliso_emtr'] = effx2
                    benefitq['puoliso_tva'] = tvax2
                else:
                    benefitq['puoliso_emtr'] = np.nan
                    benefitq['puoliso_tva'] = np.nan
            else:
                benefitq['omat_emtr'] = np.nan
                benefitq['puoliso_emtr'] = np.nan
                benefitq['omat_tva'] = np.nan
                benefitq['puoliso_tva'] = np.nan

            benefitq['omat_potential_wage'] = potential_wage
            benefitq['puoliso_potential_wage'] = potential_spouse_wage

            if benefitq['omat_netto']<1e-6 or benefitq['puoliso_netto']<1e-6:
                if benefitq['omat_netto']<1e-6:
                    benefitq['omat_netto'] = 1.0
                    if benefitq['puoliso_netto'] > 2.0:
                        benefitq['puoliso_netto'] -= 1.0
                else:
                    benefitq['puoliso_netto'] = 1.0
                    if benefitq['omat_netto'] > 2.0:
                        benefitq['omat_netto'] -= 1.0

            # laske_tulot_v3 (set_equal=True) jakaa kotitalouden nettotulot N puoliksi.
            # Hyödyssä kummankin kulutus on N/couple_equivalence_scale, joten skaalataan N/2 -> N/scale.
            # benefitq jää kirjanpidolliseksi (omat_netto+puoliso_netto = netto).
            couple_factor = 2.0/self.couple_equivalence_scale
            netto_omat = benefitq['omat_netto']*12*couple_factor
            netto_puoliso = benefitq['puoliso_netto']*12*couple_factor
        else: # ei pariskunta
            if employment_state in [5,6,7]: # vanhempainvapaalla
                if spouse_empstate not in [5,6,7] or (spouse_empstate in [5,6,7] and g>p_g):
                    c3=children_under3
                    c7=children_under7
                    c18=children_under18
                    p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                    self.setup_children(p,puoliso,employment_state,-1,c3,c7,c18,children_under18)
                    self.setup_asumismenot(employment_state,0,-1,children_under18,p)
                else: # molemmat ei vanhempainvapaalla yhtä aikaa niin että saavat lapsilisät
                    # lapset 0 tässä, yksinkertaistus
                    p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                        0,0,0,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                    c3,c7,c18=0,0,0
                    self.setup_children(p,puoliso,employment_state,spouse_empstate,c3,c7,c18,children_under18)
                    self.setup_asumismenot(employment_state,0,-1,0,p)
            elif employment_state!=15 and (g>p_g or spouse_empstate==15) and spouse_empstate not in [5,6,7]:
                # lapset itsellä, ei puolisolla. tässä epäsymmetria
                c3=children_under3
                c7=children_under7
                c18=children_under18
                p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                    c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                self.setup_children(p,puoliso,employment_state,-1,children_under3,children_under7,children_under18,children_under18)
                self.setup_asumismenot(employment_state,0,-1,children_under18,p)
            else:
                # lapset 0 tässä, yksinkertaistus
                p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                    0,0,0,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                c3,c7,c18=0,0,0
                self.setup_children(p,puoliso,employment_state,spouse_empstate,0,0,0,children_under18)
                self.setup_asumismenot(employment_state,0,-1,0,p)

            netto1,benefitq1 = self.ben.laske_tulot_v3(p,include_takuuelake = self.include_takuuelake,split_costs=True,add_kansanelake=False,set_equal=False) # kansaneläke jo mukana

            if spouse_empstate in [5,6,7]:
                if employment_state not in [5,6,7] or (employment_state in [5,6,7] and p_g>g):
                    pc3=children_under3
                    pc7=children_under7
                    pc18=children_under18
                    p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              children_under3,children_under7,children_under18,puoliso=0,irtisanottu=puoliso_irtisanottu,
                              karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                    self.setup_children(p2,puoliso,spouse_empstate,-1,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(spouse_empstate,0,-1,pc18,p2)
                else:
                    p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              0,0,0,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                    self.setup_children(p2,puoliso,spouse_empstate,-1,0,0,0,children_under18)
                    self.setup_asumismenot(spouse_empstate,0,-1,0,p2)
                    pc3,pc7,pc18 = 0,0,0
            elif spouse_empstate!=15 and (g<p_g or employment_state==15) and employment_state not in [5,6,7]:
                # lapsilisat maksetaan puolisolle
                pc3=children_under3
                pc7=children_under7
                pc18=children_under18
                p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                          pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                self.setup_children(p2,puoliso,spouse_empstate,-1,pc3,pc7,pc18,pc18)
                self.setup_asumismenot(spouse_empstate,0,-1,pc18,p2)
                pc3=children_under3
                pc7=children_under7
                pc18=children_under18
            else:
                p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                          0,0,0,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='') 
                self.setup_children(p2,puoliso,spouse_empstate,-1,0,0,0,children_under18)
                self.setup_asumismenot(spouse_empstate,0,-1,0,p2)
                pc3,pc7,pc18 = 0,0,0

            netto2,benefitq2 = self.ben.laske_tulot_v3(p2,include_takuuelake = self.include_takuuelake,omat='puoliso_',puoliso='omat_',omatalku='',
                                                       puolisoalku='puoliso_',split_costs=True,add_kansanelake=False,set_equal=False,include_commuting=True) # switch order
            netto = netto1+netto2

            if self.include_emtr:
                emtr_tilat={0,1,4,5,6,7,10,11,13,14}
                if employment_state in emtr_tilat:
                    printtaa=True
                    e0,e1,w0,w1,ow0,ow1 = self.setup_contrafactual(employment_state,wage,potential_wage,unempwage_basis,kassanjasen,unempwage)

                    p0 = self.setup_benefits(w0,ow0,main_kansanelake,tyoelake,e0,pt_state,0,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(p0,0,e0,employment_state,c3,c7,c18,c18)
                    self.setup_asumismenot(e0,0,employment_state,c18,p0)

                    p1 = self.setup_benefits(w1,ow1,main_kansanelake,tyoelake,e1,pt_state,time_in_state,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(p1,0,e1,employment_state,c3,c7,c18,c18)
                    self.setup_asumismenot(e1,0,employment_state,c18,p1)
                    if w1<1.0 or w1<w0+1.0:
                        print('omat',employment_state,w0,w1)
                        self.render()

                    nettox,_,tvax = self.marg.comp_emtr(p0,p1,w1,dt=1200)#,display=printtaa)
                    _,effx,_ = self.marg.comp_emtr(p,p,wage,dt=1200)
                    benefitq1['omat_emtr'] = effx
                    benefitq1['omat_tva'] = tvax
                else:
                    benefitq1['omat_emtr'] = np.nan
                    benefitq1['omat_tva'] = np.nan

                if spouse_empstate in emtr_tilat:
                    pe0,pe1,pw0,pw1,pow0,pow1 = self.setup_contrafactual(spouse_empstate,spouse_wage,potential_spouse_wage,puoliso_unempwage_basis,kassanjasen,puoliso_unempwage)
                    pp0 = self.setup_benefits(pw0,pow0,spouse_kansanelake,puoliso_tyoelake,pe0,spouse_pt_state,0,ika,puoliso_used_unemp_benefit,
                              pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(pp0,0,pe0,spouse_empstate,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(pe0,0,spouse_empstate,pc18,pp0)
                    if pw1<1.0 or pw1<pw0+1.0:
                        print('puoliso',spouse_empstate,pw0,pw1)
                        self.render()

                    pp1 = self.setup_benefits(pw1,pow1,spouse_kansanelake,puoliso_tyoelake,pe1,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(pp1,0,pe1,spouse_empstate,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(pe1,0,spouse_empstate,pc18,pp1)

                    nettox2,_,tvax2 = self.marg.comp_emtr(pp0,pp1,pw1,dt=1200,alku='')
                    _,effx2,_ = self.marg.comp_emtr(p2,p2,spouse_wage,dt=1200,alku='')

                    benefitq2['puoliso_emtr'] = effx2
                    benefitq2['puoliso_tva'] = tvax2
                else:
                    benefitq2['puoliso_emtr'] = np.nan
                    benefitq2['puoliso_tva'] = np.nan
            else:
                benefitq1['omat_emtr'] = np.nan
                benefitq2['puoliso_emtr'] = np.nan
                benefitq1['omat_tva'] = np.nan
                benefitq2['puoliso_tva'] = np.nan

            benefitq1['omat_potential_wage'] = potential_wage
            benefitq2['puoliso_potential_wage'] = potential_spouse_wage

            if netto1<1 and debug:
                print(f'netto<1, omat tila {employment_state}',wage,benefitbasis,main_kansanelake,tyoelake,time_in_state,ika,children_under3,children_under7,children_under18)
            if netto2<1 and puoliso>0 and debug:
                print(f'netto<1, spouse {spouse_empstate}',spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_time_in_state,ika)

            if (benefitq1['omat_netto']<1e-6 or benefitq2['puoliso_netto']<1e-6) and debug:
                print(f'omat netto {employment_state}: ',benefitq1['omat_netto'])
                print(f'puoliso netto {spouse_empstate}: ',benefitq2['puoliso_netto'])

            netto_omat=benefitq1['omat_netto']*12
            netto_puoliso=benefitq2['puoliso_netto']*12

            benefitq = self.ben.add_q(benefitq1,benefitq2)
            benefitq['netto'] = netto
            netto=netto*12

        return netto,benefitq,netto_omat,netto_puoliso

    def seed(self, seed: Optional[int] =None):
    #    '''
    #    Open AI interfacen mukainen seed-funktio, joka alustaa satunnaisluvut
    #    '''
        #self.np_random, seed = seeding.np_random(seed)

        '''
        Gym-rajapinnan mukainen siemen: alustaa siirtymien ja alkutilan satunnaisluvut.
        '''
        self.env_seed(move_seed=seed, init_seed=seed)

        return [seed]

    def env_seed(self, move_seed=None,init_seed=None):
        '''
        Alustetaan envin oma satunnaislukugeneraattori self.np_random.
        Globaaliin numpy- tai Python-satunnaislukutilaan ei kosketa, joten saman prosessin
        envit ja muu koodi eivät vaikuta toistensa satunnaislukuihin.
        Kaikki satunnaisuus tulee yhdestä generaattorista, joten init_seed on
        käytössä vain jos move_seed puuttuu.
        '''
        seed = move_seed if move_seed is not None else init_seed
        if seed is not None:
            self.np_random, _ = seeding.np_random(seed)
            if self.plotdebug:
                print('env seed',seed)

    def rng_uniform(self,low: float,high: float) -> float:
        '''
        Tasajakauma välillä [low,high) envin omalla generaattorilla.
        Sama kaava kuin Pythonin uniform-funktiossa, joten toimii myös kun low > high.
        '''
        return low + (high-low)*self.np_random.random()

    def rng_choice(self,values,weights):
        '''
        Arpoo yhden alkion values-taulukosta painoilla weights envin omalla generaattorilla.
        Sama algoritmi kuin Pythonin choices-funktiossa (kumulatiiviset painot + bisect),
        jotta jakauma ei muutu myöskään silloin, kun painoissa on negatiivisia arvoja
        (initial_weights-taulukossa on niitä joillakin ryhmillä).
        '''
        cum_weights = list(itertools.accumulate(float(w) for w in weights))
        r = self.np_random.random()*cum_weights[-1]
        return values[bisect.bisect(cum_weights,r,0,len(values)-1)]

    def scale_pension(self,pension: float,age: float,scale: bool = True,unemp_after_ra: float = 0,elinaikakerroin: bool = True):
        '''
        Elinaikakertoimen ja lykkäyskorotuksen huomiointi
        '''
        if elinaikakerroin:
            eak = self.elinaikakerroin
        else:
            eak = 1

        if scale:
            if self.plotdebug:
                print('scale pension','eak',eak,'pension',pension,'age',age,'unemp_after_ra',unemp_after_ra,'kerroin',eak*pension*self.elakeindeksi*(1+0.048*(age-self.min_retirementage-unemp_after_ra)) )

            return eak*pension*self.elakeindeksi*(1.0+0.048*(age - self.min_retirementage - unemp_after_ra))
        else:
            return eak*pension*self.elakeindeksi


#############################
#
# STATE TRANSITIONS
#
#############################

    def move_to_parttime(self, p: Person, age: float) -> None:
        '''
        Siirtymä osa-aikaiseen työskentelyyn
        Päivittää henkilön p paikallaan.
        '''
        p.empstate = 10 # switch to part-time work
        p.paid_wage,pt_factor,_ = self.get_paid_wage(p.wage,p.empstate,p.pt_action)
        p.tyoura += self.timestep
        p.tis = self.timestep
        p.pinkslip = False
        p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi
        p.basis_wage=0


    def move_to_fulltime(self, p: Person, age: float) -> None:
        '''
        Siirtymä täysiaikaiseen työskentelyyn
        Päivittää henkilön p paikallaan.
        '''
        p.empstate = 1 # töihin
        p.pinkslip = False
        p.paid_wage,_,_ = self.get_paid_wage(p.wage,p.empstate,p.pt_action)
        p.tyoura += self.timestep
        p.tis = self.timestep
        p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
        p.basis_wage=0


    def move_to_oa_fulltime(self, p: Person, wage: float, age: float, unemp_after_ra: float, scale_acc: bool = True, has_spouse: bool = False) -> None:
        '''
        Siirtymä vanhuuseläkkeelle
        Päivittää henkilön p paikallaan.
        '''
        p.basis_wage=0

        if age >= self.min_retirementage:
            if p.empstate in {2,8,9}: # ve, ve+työ, ve+osatyö
                p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa
                p.kansanelake = p.kansanelake * self.kelaindeksi
                p.empstate = 9
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)
            elif p.empstate==3:
                raise ValueError('error: moved from disability to oa_fulltime')
                p.paid_wage = -1
            elif p.empstate==4:
                # lykkäyskorotus
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
                if self.include_kansanelake:
                    # vähentämätön kansaneläke
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse,disability=True)*12*self.asumisaika_kerroin(p,age,disability=True) # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                else:
                    p.kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                p.pension=0
                unemp_after_ra = 0
                p.empstate = 9
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)
            else:
                # lykkäyskorotus
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
                if self.include_kansanelake:
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse)*12*self.asumisaika_kerroin(p,age) # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                else:
                    p.kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                p.pension=0
                unemp_after_ra = 0
                p.empstate = 9
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)

            if p.paid_wage<1.0:
                print(f'state {p.empstate} wage {wage} paid_wage {p.paid_wage} age {age} is_spouse {p.is_spouse}')
                self.render()

            p.tis = self.timestep
            alkanut_ansiosidonnainen = 0
            p.ove_paid = False
        else: # työvoiman ulkopuolella
            p.tis=0
            p.empstate = 2
            wage=0
            p.tis += self.timestep
            p.ove_paid = False
            p.paid_wage=0


    def move_to_student(self, p: Person, age: float, has_spouse: bool = False) -> None:
        '''
        Siirtymä opiskelijaksi
        Tässä ei muuttujien päivityksiä, koska se tehdään jo muualla!
        Työvoiman ulkopuolelta (11) tulevalle arvotaan uusi aika ulkopuolelle siirtymiseen: ulkopuolella
        ajastin on aika ulkopuolelta poistumiseen, eikä sen umpeutuminen saa siirtää opiskelijaa takaisin ulkopuolelle.
        Päivittää henkilön p paikallaan.
        '''
        if p.empstate == 11:
            p.until_outsider = self.comp_time_to_outsider(12,age,p.g,has_spouse,prefnoise=p.prefnoise) # state 12 is not 11
        p.basis_wage=0
        p.empstate = 12
        p.tis = self.timestep
        p.pinkslip = False
        p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
        p.until_student = self.comp_time_to_study(p.empstate,age,p.g)
        #karenssia_jaljella=0

        p.paid_wage,p.pt_factor,_ = self.get_paid_wage(p.wage,p.empstate,p.pt_action)
        #if pt_factor>0:
        #    tyoura += self.timestep


    def move_to_oa_parttime(self, p: Person, wage: float, age: float, unemp_after_ra: float, scale_acc: bool = True, has_spouse: bool = False) -> None:
        '''
        Siirtymä vanhuuseläkkeelle

        pension on tuleva eläke
        tyoelake on maksettava eläke
        kansaneläke on maksettava eläke, muuten se on 0
        Päivittää henkilön p paikallaan.
        '''
        p.basis_wage=0
        
        if age >= self.min_retirementage:
            if p.empstate in {2,8,9}: # ve, ve+työ, ve+osatyö
                p.tyoelake_maksussa = self.elakeindeksi * p.tyoelake_maksussa
                p.kansanelake = p.kansanelake * self.kelaindeksi
                p.empstate = 8
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)
            elif p.empstate==3:
                raise ValueError('error: moved from disability to oa_parttime')
                p.paid_wage = -1
            elif p.empstate==4:
                # lykkäyskorotus
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
                if self.include_kansanelake:
                    # ei lykkäyskorotusta
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse,disability=True)*12*self.asumisaika_kerroin(p,age,disability=True) # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                else:
                    p.kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                p.pension=0
                p.empstate = 8
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)
                unemp_after_ra = 0
            else:
                # lykkäyskorotus
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
                if self.include_kansanelake:
                    # lykkäyskorotus
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse)*12*self.asumisaika_kerroin(p,age) # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                else:
                    p.kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                p.pension=0
                p.empstate = 8
                unemp_after_ra = 0
                p.paid_wage,pt_factor,_ = self.get_paid_wage(wage,p.empstate,p.pt_action)

            if p.paid_wage<1.0:
                print(f'state {p.empstate} wage {wage} paid_wage {p.paid_wage} age {age} is_spouse {p.is_spouse}')
                self.render()

            p.tis = self.timestep
            alkanut_ansiosidonnainen = 0
            p.ove_paid = False
        else: # työvoiman ulkopuolella
            p.tis=0
            p.empstate = 2
            wage=0
            p.tis += self.timestep
            p.paid_wage=0
            p.ove_paid = False


    def move_to_ove(self, p: Person, age: float) -> None:
        '''
        Aloittaa osittaisen varhennetun vanhuuseläkkeen maksun nykyisessä tilassa (tila ei muutu).
        Päivittää henkilön p paikallaan.
        '''
        if not self.include_ove:
            p.ove_paid = False
            return

        if p.ove_paid:
            print('Moving to OVE twice')
            raise NotImplementedError('failure')
            exit()

        if p.empstate in {2,3,8,9}: # ei eläkettä maksuun
            print('move_to_ove: From incorrect state',p.empstate)
            raise NotImplementedError('failure')
            exit()
        else:
            p.tyoelake_maksussa = p.tyoelake_maksussa + self.scale_pension(self.ove_ratio*p.pension,age,scale=True,unemp_after_ra=p.unemp_after_ra)/self.elakeindeksi # ei eläkeindeksi tässä
            p.pension = (1-self.ove_ratio)*p.pension # *self.palkkakerroin, tässä ei indeksoida, koska pension_accrual hoitaa tämän
            p.ove_paid = True


    def move_to_retirement(self, p: Person, age: float, unemp_after_ra: float, all_acc: bool = True, scale_acc: bool = True, has_spouse: bool = False, early: bool = False) -> None:
        '''
        Moving to retirement
        Päivittää henkilön p paikallaan.
        '''
        p.basis_wage=0
        p.tis = 0.0
        if age >= self.max_retirementage:
            p.paid_wage=0
            if p.empstate in {2,8,9}: # ve, ve+työ, ve+osatyö
                # ei lykkäyskorotusta
                p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa+self.scale_pension(p.pension,age,scale=False,unemp_after_ra=unemp_after_ra)
                if self.include_kansanelake:
                    p.kansanelake = p.kansanelake * self.kelaindeksi
                else:
                    p.kansanelake = 0
                p.pension = 0
                p.empstate = 2
            elif p.empstate==3: # tk
                # do nothing
                p.empstate=3
                p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa+self.scale_pension(p.pension,age,scale=False,unemp_after_ra=unemp_after_ra)
                if self.include_kansanelake:
                    p.kansanelake = p.kansanelake * self.kelaindeksi
                else:
                    p.kansanelake = 0
                p.pension = 0
            else: # ei vielä eläkkeellä
                # lykkäyskorotus
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
                if self.include_kansanelake:
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse)*12*self.asumisaika_kerroin(p,age) # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                else:
                    p.kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                p.pension = 0
                p.empstate = 2

            p.tis = self.timestep
            alkanut_ansiosidonnainen = False
            p.ove_paid = False
            p.until_student,p.until_outsider=100,100
        elif age >= self.min_retirementage or (age >= self.min_retirementage_putki and p.empstate == 4) or early:
            p.paid_wage=0
            if all_acc:
                if p.empstate in {2,8,9}: # ve, ve+työ, ve+osatyö
                    p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa
                    p.kansanelake = p.kansanelake * self.kelaindeksi
                    p.empstate = 2
                elif p.empstate==3: # tk
                    # do nothing
                    p.empstate = 3
                    p.ove_paid=False
                    p.tyoelake_maksussa = self.elakeindeksi * p.tyoelake_maksussa
                    p.kansanelake = p.kansanelake * self.kelaindeksi
                elif p.empstate==4: # putki
                    # lykkäyskorotus
                    p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi + p.pension
                    if self.include_kansanelake: # ei varhennnusvähennystä putken tapauksessa
                        p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse,disability=True)*12*self.asumisaika_kerroin(p,age,disability=True) # ben-modulissa palkat kk-tasolla
                        if self.plotdebug:
                            print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                    else:
                        p.kansanelake = 0
                    # lykkäys ei vähennä kansaneläkettä
                    p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                    p.pension=0
                    p.ove_paid=False
                    p.empstate = 2
                else:
                    # lykkäyskorotus
                    p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi + p.pension
                    if self.include_kansanelake:
                        p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse)*12*self.asumisaika_kerroin(p,age) # ben-modulissa palkat kk-tasolla
                        if self.plotdebug:
                            print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                    else:
                        p.kansanelake = 0
                    # lykkäys ei vähennä kansaneläkettä
                    p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - p.pension)
                    p.pension=0
                    p.ove_paid=False
                    p.empstate = 2
            elif p.empstate in {8,9}: # ve, ve+työ, ve+osatyö
                p.tyoelake_maksussa = self.elakeindeksi * p.tyoelake_maksussa
                p.kansanelake = p.kansanelake * self.kelaindeksi
                p.empstate = 2
            else:
                raise ValueError('move_to_retirement')

            p.tis = self.timestep
            alkanut_ansiosidonnainen=0
            p.ove_paid = False
            p.until_student,p.until_outsider=100,100
        else: # työvoiman ulkopuolella
            raise ValueError('move_to_retirement: retired before retirement age!!!! age',age,'employment_status',p.empstate)
            p.paid_wage=0
            p.ove_paid = True
            p.tis = 0
            p.empstate = 2
            wage = 0
            p.tis += self.timestep
            p.until_student,p.until_outsider=100,100


    def move_to_retdisab(self, p: Person, age: float) -> None:
        '''
        Siirtymä vanhuuseläkkeelle, jossa ei voi tehdä työtä
        Päivittää henkilön p paikallaan.
        '''

        if age >= self.max_retirementage:
            # ei mene täsmälleen oikein
            p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa+self.scale_pension(p.pension,age,scale=False,unemp_after_ra=p.unemp_after_ra)
            p.kansanelake = p.kansanelake * self.kelaindeksi
            p.pension = 0
        else:
            p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa
            p.kansanelake = p.kansanelake * self.kelaindeksi

        p.basis_wage = 0
        p.empstate = 3
        p.paid_wage = 0
        p.tis = self.timestep
        #wage_reduction=0.9
        alkanut_ansiosidonnainen = 0
        p.until_student,p.until_outsider = 100,100


    def tyossaoloehto(self,toe: float,tyoura: float,age: float):
        '''
        täyttyykä työssäoloehto
        '''
        if toe >= self.ansiopvraha_toe:
            return True
        else:
            return False

    def setup_unempdays_left(self,porrastus: bool =False):
        '''
        valmistaudu toen porrastukseen
        '''
        if porrastus:
            self.comp_unempdays_left = self.comp_unempdays_left_nykytila # self.comp_unempdays_left_porrastus <- kestoa ei porrasteta
            self.paivarahapaivia_jaljella = self.paivarahapaivia_jaljella_nykytila # self.paivarahapaivia_jaljella_porrastus  <- kestoa ei porrasteta
            self.comp_toe_wage = self.comp_toe_wage_porrastus
        else:
            self.comp_unempdays_left = self.comp_unempdays_left_nykytila
            self.paivarahapaivia_jaljella = self.paivarahapaivia_jaljella_nykytila
            self.comp_toe_wage = self.comp_toe_wage_nykytila

    def comp_unempdays_left_nykytila(self,kesto: float,tyoura: float,age: float,toe: float,emp: int,alkanut_ansiosidonnainen: bool,toe58: bool,old_toe: float,printti: bool =False):
        '''
        Nykytilan mukainen jäljellä olevien työttämyyspäivärahapäivien laskenta
        '''
        if emp in {2,3,8,9,13}:
            return 0

        if not self.get_kassanjasenyys():
            return 0

        toe_tayttyy = self.tyossaoloehto(toe,tyoura,age)

        if self.include_putki and (
            emp==4
            or (emp==0 and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki)
            or (emp in set ([1,10]) and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki and toe_tayttyy)
            ):
            return max(0,self.max_unemploymentbenefitage-age)

        if (not toe_tayttyy) and alkanut_ansiosidonnainen<1:
            return 0

        if toe_tayttyy:
            kesto=0

        if tyoura >= self.tyohistoria_vaatimus500 and age >= self.minage_500 and toe58:
            toekesto=max(0,self.apvkesto500-kesto)
        elif tyoura >= self.tyohistoria_vaatimus:
            toekesto=max(0,self.apvkesto400-kesto)
        else:
            toekesto=max(0,self.apvkesto300-kesto)

        return max(0,min(toekesto,self.max_unemploymentbenefitage-age))

    def paivarahapaivia_jaljella_nykytila(self,kesto: float,tyoura: float,age: float,toe58: bool,toe: float):
        '''
        Onko työttämyyspäivärahapäiviä jäljellä?
        '''
        if age >= self.max_unemploymentbenefitage:
            return False

        if not self.get_kassanjasenyys():
            return False

        if ((tyoura >= self.tyohistoria_vaatimus500 and kesto >= self.apvkesto500 and age >= self.minage_500 and toe58) \
            or (tyoura >= self.tyohistoria_vaatimus and kesto >= self.apvkesto400 and (age<self.minage_500 or tyoura<self.tyohistoria_vaatimus500 or (not toe58))) \
            or (tyoura<self.tyohistoria_vaatimus and kesto >= self.apvkesto300)):
            return False
        else:
            return True

    def comp_unempdays_left_porrastus(self,kesto: float,tyoura: float,age: float,toe: float,emp: int,alkanut_ansiosidonnainen: bool,
                                      toe58: bool,old_toe: float,printti: bool=False):
        '''
        Jäljellä olevat ansiopäivärahapäivät, kun enimmäisaika porrastetaan työssäoloehdon pituuden mukaan.
        '''
        if emp in {2,3,8,9,13}:
            return 0

        if emp==4:
            return max(0,self.max_unemploymentbenefitage-age)

        if not self.get_kassanjasenyys():
            return 0

        if (not self.tyossaoloehto(toe,tyoura,age)) and alkanut_ansiosidonnainen<1:
            return 0

        if self.tyossaoloehto(toe,tyoura,age):
            kesto=0

        if tyoura >= self.tyohistoria_vaatimus500 and age >= self.minage_500 and toe58 and not self.porrastus500:
            ret=max(0,self.apvkesto500-kesto)
        else:
            scale=21.5*12
            if self.porrastus500:
                t2=np.floor(old_toe*2)/2
                toekesto_raw=min(500,max(0,t2-0.5)*200+200)/scale
            else:
                if old_toe>=20/12:
                    toekesto_raw=400/scale
                elif old_toe>=15/12:
                    toekesto_raw=300/scale
                elif old_toe>=10/12:
                    toekesto_raw=200/scale
                elif old_toe>=5/12:
                    toekesto_raw=100/scale
                else:
                    toekesto_raw=0
                #toekesto_raw=max(0,min(toe,21/12)-0.5)*20/(21.5)+100/scale

            toekesto=np.round(toekesto_raw/self.timestep)*self.timestep

            ret=max(0,toekesto-kesto)

        return max(0,min(ret,self.max_unemploymentbenefitage-age))

    def toe_porrastus_kesto(self,kesto: float,toe: float,tyoura: float):
        '''
        Porrastetussa mallissa: onko työssäoloehdon pituuden mukaista enimmäisaikaa jäljellä.
        '''
        if toe<0.5:
            return False

        scale=21.5*12
        if self.porrastus500:
            t2=np.floor(toe*2)/2
            toekesto_raw=min(500,max(0,t2-0.5)*200+200)/scale
        else:
            if toe>=20/12:
                toekesto_raw=400/scale
            elif toe>=15/12:
                toekesto_raw=300/scale
            elif toe>=10/12:
                toekesto_raw=200/scale
            elif toe>=5/12:
                toekesto_raw=100/scale
            else:
                toekesto_raw=0
            #toekesto_raw=max(0,min(toe,21/12)-0.5)*20/(21.5)+100/scale

        toekesto=np.round(toekesto_raw/self.timestep)*self.timestep

        if kesto<toekesto:
            return True
        else:
            return False

    def paivarahapaivia_jaljella_porrastus(self,kesto: float,tyoura: float,age: float,toe58: bool,toe: float):
        '''
        Porrastetussa mallissa: onko ansiopäivärahapäiviä jäljellä.
        '''
        if age >= self.max_unemploymentbenefitage:
            return False

        if (tyoura >= self.tyohistoria_vaatimus500 and kesto >= self.apvkesto500 and age >= self.minage_500 and toe58 and not self.porrastus500) \
            or ((not self.toe_porrastus_kesto(kesto,toe,tyoura)) and (age<self.minage_500 or tyoura<self.tyohistoria_vaatimus500 or (not toe58))):
            return False
        else:
            return True

    def update_unempwage_basis(self,unempwage_basis,unempwage,use80percent):
        '''
        Tähän 80% sääntä (jos edellisestä uudelleenmäärittelystä alle vuosi, 80% suojaosa)
        '''
        if use80percent:
            return max(unempwage_basis*0.8,unempwage)
        else:
            return unempwage

    def move_to_unemp(self, p: Person, age: float, has_spouse: bool, estäväetuus: bool = False, tulee_tyosta: bool = False,
                      eroamiskarenssi: bool = True) -> None:
        '''
        Siirtymä työttämyysturvalle

        p.pinkslip: työnantaja irtisanoi -> ei karenssia
        tulee_tyosta: siirtymä tulee työstä (tilat 1, 10). Jos ei irtisanottu, työstä eroaminen antaa
            karenssin, vaikka ansiopäiväraha olisi jo alkanut (alkanut_ansiosidonnainen)
        eroamiskarenssi: False, jos siirtymä ei ole työstä eroamista (ei työsuhdetta tai työllistyminen ei
            onnistunut). Poistaa vain eroamisen karenssin; jäljellä oleva odotusaika säilyy.
        p.karenssia_jaljella sisältää sekä eroamisen karenssin että työmarkkinatuen odotusajan. Odotusaika
        kuluu työttömänä ja töissä, joten sitä voi olla jäljellä palattaessa. p.eroamiskarenssi kertoo
        etuuslaskennalle, alkoiko eroamisen karenssi tällä askeleella (toimeentulotuen alennus).
        Päivittää henkilön p paikallaan.
        '''
        p.basis_wage=0
        if age >= self.min_retirementage: # ei uusia työttämiä enää alimman ve-iän jälkeen, vanhat jatkavat
            p.pinkslip = False
            p.empstate=0
            p.unempwage_basis=0
            p.alkanut_ansiosidonnainen = False
            p.used_unemp_benefit = 0
            p.karenssia_jaljella=0
            p.paid_wage=0

            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)

            return
        else:
            tehto = self.tyossaoloehto(p.toe,p.tyoura,age)
            if (tehto or p.alkanut_ansiosidonnainen>0) and self.get_kassanjasenyys() and not estäväetuus:
                if tehto:
                    kesto=0
                    p.used_unemp_benefit=0
                    if age>=58 and self.suojasaanto_toe58: # suojasääntö 58v täyttäneille
                        p.unempwage_basis=max(p.unempwage,self.update_unempwage_basis(p.unempwage_basis,p.unempwage,False))
                    else:
                        if self.infostate.check_aareset(self.infostate.person(p.is_spouse),age):
                            p.unempwage_basis = self.update_unempwage_basis(p.unempwage_basis,p.unempwage,True)
                        else:
                            p.unempwage_basis = self.update_unempwage_basis(p.unempwage_basis,p.unempwage,False)
                    self.infostate.set_enimmaisaika(self.infostate.person(p.is_spouse),age) # resetoidaan enimmäisaika

                    jaljella = self.paivarahapaivia_jaljella(kesto,p.tyoura,age,p.toe58,p.toekesto)
                else:
                    kesto=p.used_unemp_benefit
                    if self.porrasta_toe:
                        jaljella = self.paivarahapaivia_jaljella(kesto,p.tyoura,age,p.toe58,self.infostate.comp_oldtoe(self.infostate.person(p.is_spouse)))
                    else:
                        jaljella = self.paivarahapaivia_jaljella(kesto,p.tyoura,age,p.toe58,p.toekesto) # toe ei vaikuta

                if jaljella: # jos ei kassanjäsen, ei voi olla jäljellä
                    p.empstate = 0 # siirto ansiosidonnaiselle
                    # ansiopäivärahassa ei odotusaikaa eikä koulutusvaatimusta; vain eroamisen karenssi.
                    # Mahdollinen jäljellä oleva työmarkkinatuen odotusaika ei siirry ansiopäivärahalle.
                    if p.pinkslip>0 or not eroamiskarenssi or (p.alkanut_ansiosidonnainen>0 and not tulee_tyosta): # muuten ei oikeutta ansiopäivärahaan karenssin vuoksi
                        p.used_unemp_benefit += self.timestep
                        p.karenssia_jaljella = 0.0
                    else:
                        p.karenssia_jaljella = self.karenssi_kesto # työstä eroaminen ilman pätevää syytä
                        p.eroamiskarenssi = True
                    p.alkanut_ansiosidonnainen = True
                else: # kassan jäsen, mutta päivät loppu
                    if self.include_putki and age >= self.min_tyottputki_ika and p.tyoura >= self.tyohistoria_tyottputki:
                        p.empstate = 4 # siirto lisäpäiville
                        p.used_unemp_benefit += self.timestep
                        p.karenssia_jaljella=0.0
                        p.alkanut_ansiosidonnainen = True
                    else:
                        # ansiopäivärahan enimmäisaika täynnä -> työmarkkinatuelle ilman odotusaikaa
                        p.empstate = 13 # siirto työmarkkinatuelle
                        p.unempwage_basis=0
                        p.alkanut_ansiosidonnainen = False
                        p.karenssia_jaljella=0

            else:
                p.empstate = 13 # siirto työmarkkinatuelle
                p.alkanut_ansiosidonnainen = False
                p.unempwage_basis=0
                eroaa = eroamiskarenssi and not p.pinkslip # työstä eroaminen ilman pätevää syytä
                karenssi = self.karenssi_kesto if eroaa else 0.0
                p.eroamiskarenssi = eroaa
                if tehto: # työssäoloehto täyttyy (peruspäiväraha ilman kassaa): ei odotusaikaa, jäljellä oleva raukeaa
                    p.karenssia_jaljella = karenssi
                else:
                    # jäljellä oleva odotusaika, uusi eroamisen karenssi ja (ensimmäisellä kerralla) odotusaika kulkevat rinnakkain
                    p.karenssia_jaljella = max(p.karenssia_jaljella,karenssi,self.comp_tmtuki_odotusaika(p.humancapital,p.is_spouse))

            #time_in_state=0
            p.paid_wage=0

            p.tis = self.timestep

            p.pinkslip = p.pinkslip


    def comp_tmtuki_odotusaika(self,humancapital: float,is_spouse: bool) -> float:
        '''
        Työmarkkinatuen odotusaika (21 vk): henkilöllä ei ole ammatillista koulutusta (opiskeluaika
        humancapital <= odotusaika_koulutusraja) eikä hän ole aiemmin ollut työttömyysturvalla (0, 4, 13),
        jolloin odotusaika olisi jo kulunut. Ikä ei vaikuta.
        '''
        if humancapital > self.odotusaika_koulutusraja:
            return 0.0
        h = self.infostate.person(is_spouse)
        if np.any(np.isin(h.states[:h.latest+1],(0,4,13))):
            return 0.0
        return self.tmtuki_odotusaika

    def update_karenssi(self,karenssia_jaljella: float):
        '''
        Vähentää jäljellä olevaa karenssia yhdellä aika-askeleella.
        '''
        karenssia_jaljella=max(0,karenssia_jaljella-self.timestep)
        return karenssia_jaljella

    def move_to_outsider(self, p: Person, age: float, puoliso: bool) -> None:
        '''
        Siirtymä työvoiman ulkopuolelle
        Päivittää henkilön p paikallaan.
        '''
        p.empstate = 11 # switch
        p.tis = self.timestep
        p.pinkslip,p.paid_wage,p.basis_wage = False,0,0  # karenssi jos siirtyy työttömäksi
        # karenssia_jaljella (odotusaika) säilyy: ei kulu työvoiman ulkopuolella
        p.until_outsider = self.comp_time_to_outsider(p.empstate,age,p.g,puoliso)

        if not p.moved:
            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi


    def move_to_svraha(self, p: Person, age: float) -> None:
        '''
        Siirtymä sairaspäivärahalle aktiivista, ei eläkkeeltä.

        Työsuhde (p.tyosuhde) säilyy lähtötilasta: työsuhteessa oleva voi palata omaan työhön.
        Päivittää henkilön p paikallaan.
        '''
        self.update_tyosuhde(p) # lähtötilan mukaan
        p.empstate = 14 # sv-päiväraha
        p.kansanelake = p.kansanelake * self.kelaindeksi
        p.basis_wage = self.infostate.comp_svpaivaraha_1v(self.infostate.person(p.is_spouse))
        p.paid_wage,pt_factor,_ = self.get_paid_wage(0,p.empstate,0,p.old_paid_wage,0,tyosuhde=p.tyosuhde)
        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        p.tis = self.timestep
        #pinkslip = True # ei karenssia jos siirty työttömäksi
        p.until_disab = 1.0 # self.comp_until_disab(g,age,state=employment_status)


    def move_to_disab(self, p: Person, age: float, has_spouse: bool, children_under18: int) -> None:
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä.
        Päivittää henkilön p paikallaan.
        '''
        if age<self.max_svbenefitage: # ensisijaisuusaika sv-päivärahaa
            self.move_to_svraha(p, age)
        else:
            self.move_to_disab_state(p, age, has_spouse, children_under18)

    def move_to_disab_state(self, p: Person, age: float, has_spouse: bool, children_under18: int) -> None:
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä
        Päivittää henkilön p paikallaan.
        '''
        p.empstate = 3 # tk
        p.paid_wage=0
        p.basis_wage=0
        if age<self.min_retirementage:
            wage5y,realwage = self.infostate.comp_5y_ave_wage(self.infostate.person(p.is_spouse))
            if p.is_spouse:
                self.spouse_dis_wage5y = realwage/5
            else:
                self.main_dis_wage5y = realwage/5

            if realwage > self.min_disab_tulevaaika: # oikeus tulevaan aikaan, tosin tässä 5v ajalta laskettuna
                if self.retage70:
                    if self.tulevaaika70:
                        p.basis_wage = self.elinaikakerroin*(p.pension)+self.acc/self.timestep*wage5y*max(0,self.min_retirementage-age) # FIXME 2027
                    else:
                        p.basis_wage = self.elinaikakerroin*(p.pension)+self.acc/self.timestep*wage5y*max(0,min(65,self.min_retirementage)-age) # FIXME 2027
                else:
                    p.basis_wage = self.elinaikakerroin*(p.pension)+self.acc/self.timestep*wage5y*max(0,self.min_retirementage-age) # FIXME 2027
                p.tyoelake_maksussa=(p.tyoelake_maksussa+p.basis_wage)*self.elakeindeksi
            else:
                p.tyoelake_maksussa=(p.tyoelake_maksussa+self.elinaikakerroin*p.pension)*self.elakeindeksi

            if self.include_kansanelake:
                p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa/12,1-has_spouse,disability=True,lapsia=children_under18)*12*self.asumisaika_kerroin(p,age,disability=True) # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
                    if realwage > self.min_disab_tulevaaika:
                        print('disab',realwage,self.min_disab_tulevaaika)
                    else:
                        print('disab',realwage,self.min_disab_tulevaaika,' EI TULEVAA AIKAA')
            else:
                p.kansanelake = 0

            p.pension=0
            alkanut_ansiosidonnainen=0
            p.tis = self.timestep
            p.ove_paid = False # ?? oikein??
        else:
            # siirtymä vanhuuseläkkeelle, lykkäyskorotus, ei tulevaa aikaa
            p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi + p.pension
            if self.include_kansanelake:
                p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa*self.elinaikakerroin/12,1-has_spouse,lapsia=children_under18)*12*self.asumisaika_kerroin(p,age) # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',p.tyoelake_maksussa,'kansanelake',p.kansanelake)
            else:
                p.kansanelake = 0
            # lykkäys ei vähennä kansaneläkettä
            p.tyoelake_maksussa += (self.scale_pension(p.pension,age,scale=True,unemp_after_ra=p.unemp_after_ra) - p.pension)
            p.pension=0

            p.tis = self.timestep
            alkanut_ansiosidonnainen=0
            p.ove_paid = False
            #wage_reduction=0.60 # vastaa määritelmää

        p.until_disab=100.0
        until_student=100.0
        until_outsider=100.0
        p.life_left = p.life_left # should be self.comp_life_left(group,age,3) but group is not known
        p.pinkslip = False

        # tässä pitäisi päivittää myös elinaika

    def comp_familypension(self,has_spouse: bool,de_emp_state: int,spouse_empstate: int,de_paid_pension: float,de_pension: float,age: float,
                            spouse_paid_pension: float,spouse_pension: float,children_under18: int,recipient_is_spouse: bool):
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä
        '''
        if spouse_empstate==15:
            return 0

        if not has_spouse:
            return spouse_paid_pension

        if de_emp_state in {2,3,8,9}:
            add_pension=0.5*de_paid_pension
        elif age<self.min_retirementage:
            dis_wage5y,_ = self.infostate.comp_5y_ave_wage(self.infostate.person(not recipient_is_spouse))
            dis_pension=(de_paid_pension+self.elinaikakerroin*(de_pension+self.acc/self.timestep*dis_wage5y*max(0,self.min_retirementage-age)))*self.elakeindeksi
            add_pension=0.5*dis_pension
        else:
            tyoelake = de_paid_pension*self.elakeindeksi + self.scale_pension(de_pension,age,scale=True,unemp_after_ra=0)
            add_pension=0.5*tyoelake

        if spouse_empstate in {2,3,8,9}:
            omaelake = spouse_paid_pension
        elif age<self.min_retirementage:
            oma_wage5y,_ = self.infostate.comp_5y_ave_wage(self.infostate.person(recipient_is_spouse))
            omaelake=(spouse_paid_pension+self.elinaikakerroin*(spouse_pension+self.acc/self.timestep*oma_wage5y*max(0,self.min_retirementage-age)))*self.elakeindeksi
        else:
            omaelake = spouse_paid_pension*self.elakeindeksi + self.scale_pension(spouse_pension,age,scale=True,unemp_after_ra=0)

        vahennysperuste = 732.50*12
        vahennys = 0.5*max(0,omaelake-vahennysperuste)
        leskenelake = max(0,add_pension-vahennys)

        if self.plotdebug:
            print(f'puolison tyoelake {omaelake} ja leskenelake {leskenelake}')

        spouse_paid_pension += leskenelake

        return spouse_paid_pension

    def move_to_deceiced(self, p: Person):
        '''
        Siirtymä tilaan kuollut
        Päivittää henkilön p paikallaan; palauttaa puoliso-lipun (False).
        '''
        p.empstate = 15 # deceiced
        p.wage = 0
        p.pension = 0
        p.tyoelake_maksussa = 0
        p.tis = 0
        alkanut_ansiosidonnainen = 0
        puoliso = False
        p.basis_wage = 0
        p.kansanelake = 0
        p.humancapital = 0

        if self.mortplot:
            self.plotdebug=True

        return puoliso

    def draw_time_to_abroad(self, age: float, abroad: bool, ulkomaalaistausta: bool) -> float:
        '''
        Arpoo sinkun tai parin ajan (v) seuraavaan muuttoon iästä age alkaen: Suomessa maastamuuttoon
        (emigration_rate_native / _immigrant iän mukaan), ulkomailla paluuseen (return_rate; ulkomaalaistaustaiset
        eivät palaa). Muutto tapahtuu askeleella k (0 = askeleella, joka alkaa iässä age), palautus k*timestep.
        Sama jakauma kuin askelittainen arvonta todennäköisyyksillä rate[int(ikä)]. Jos muuttoa ei tapahdu ennen
        max_age:a (tai ei koskaan), palautus on states.time_to_abroad_cap.
        '''
        cap = self.states.time_to_abroad_cap
        if not self.include_emigration or not self.randomness or (abroad and ulkomaalaistausta):
            return cap
        n = int(round((self.max_age-age)/self.timestep))+1
        if n <= 0:
            return cap
        rate = self.return_rate if abroad else (self.emigration_rate_immigrant if ulkomaalaistausta else self.emigration_rate_native)
        ika = np.minimum((age+self.timestep*np.arange(n)+1e-6).astype(int),rate.shape[0]-1)
        surv = np.cumprod(1.0-rate[ika]) # todennäköisyys, ettei muuttoa askeleeseen k mennessä (k mukaan lukien)
        u = self.np_random.random() # käänteismuunnos: muutto ensimmäisellä askeleella, jolla surv <= u
        hit = np.nonzero(surv <= u)[0]
        if len(hit) == 0:
            return cap
        return float(hit[0]*self.timestep)

    def migrate(self, persons: Tuple[Person,...], age: float, time_to_abroad: float, ulkomaalaistausta: bool,
                has_spouse: bool) -> Tuple[float,int,int]:
        '''
        Muuttopäätös ajastimen time_to_abroad mukaan henkilöille persons (pari yhdessä tai sinkku yksin).
        Kun aikaa on jäljellä 0: ulkomailla olevat palaavat, muuten kaikki muuttavat ulkomaille, paitsi jos joku on
        työkyvyttömyyseläkkeellä tai äitiys- tai isyysvapaalla (NO_EMIGRATION_STATES), jolloin uusi ajankohta arvotaan.
        Palauttaa (seuraavan askeleen ajastin, maastamuuttoja, paluita).
        '''
        cap = self.states.time_to_abroad_cap
        if time_to_abroad >= 0.5*self.timestep:
            return (time_to_abroad-self.timestep if time_to_abroad < cap else cap),0,0
        if any(p.empstate==16 for p in persons):
            for p in persons:
                if p.empstate==16:
                    self.move_from_abroad(p, age, has_spouse)
            return self.draw_time_to_abroad(age+self.timestep,False,ulkomaalaistausta),0,1
        if any(p.empstate in self.NO_EMIGRATION_STATES for p in persons):
            return self.draw_time_to_abroad(age+self.timestep,False,ulkomaalaistausta),0,0
        for p in persons:
            self.move_to_abroad(p, age)
            p.moved = True
        return self.draw_time_to_abroad(age+self.timestep,True,ulkomaalaistausta),1,0

    def asumisaika_kerroin(self, p: Person, age: float, disability: bool = False) -> float:
        '''
        Kansaneläkkeen suhteutus Suomessa asumisaikaan (kansaneläkelaki): täysi kansaneläke, jos henkilö on asunut
        Suomessa vähintään 80 % ajasta 16-vuotiaasta eläkkeen alkamiseen, muuten osaeläke asumisajan suhteessa.
        Kansaneläkkeen saaminen edellyttää vähintään 3 vuoden asumista Suomessa 16 vuoden iän jälkeen (paitsi ennen
        19 vuoden ikää työkyvyttömäksi tullut Suomessa 16-vuotiaasta asunut).
        Työkyvyttömyyseläkkeessä aika eläkkeen alkamisesta alimpaan vanhuuseläkeikään luetaan asumisajaksi (yksinkertaistus).
        Kerroin lasketaan eläkkeen alkaessa ja pysyy sen jälkeen ennallaan (p.kansanelake indeksoidaan).

        Käytössä vain, kun asumisaika on tilassa (muuttoliike mukana); muuten kerroin on 1.
        FIXME: kerroin kertoo lopullisen (työeläkkeellä vähennetyn) kansaneläkkeen; takuueläkkeen 3 vuoden asumisaikaehtoa ei ole.
        '''
        if not self.states.include_asumisaika:
            return 1.0
        # 3 vuoden vaatimus ei koske ennen 19 vuoden ikää työkyvyttömäksi tullutta, joka on asunut Suomessa 16-vuotiaasta
        if p.asumisaika < 3.0 and not (disability and p.asumisaika >= age-16.0-1e-6):
            return 0.0
        if disability and age < self.min_retirementage:
            asuttu = p.asumisaika + (self.min_retirementage - age)
            vaadittu = 0.8*(self.min_retirementage - 16.0)
        else:
            asuttu = p.asumisaika
            vaadittu = 0.8*max(1.0, age - 16.0)
        return float(min(1.0, asuttu/vaadittu))

    def move_to_abroad(self, p: Person, age: float) -> None:
        '''
        Maastamuutto: henkilö siirtyy tilaan 16 (ulkomailla). Oikeus Suomessa karttuneeseen työeläkkeeseen säilyy,
        muu sosiaaliturva (myös kansaneläke ja takuueläke) loppuu. Maksussa oleva työeläke jatkuu ulkomaille.
        Vanhuuseläkeiän täyttänyt nostaa karttuneen eläkkeen muuttaessaan (lykkäyskorotuksella, jos ei vielä eläkkeellä).
        Päivittää henkilön p paikallaan.
        '''
        if age >= self.min_retirementage and p.pension > 0:
            if p.empstate in {2,3,8,9}:
                p.tyoelake_maksussa += self.scale_pension(p.pension,age,scale=False)/self.elakeindeksi
            else:
                p.tyoelake_maksussa += self.scale_pension(p.pension,age,scale=True,unemp_after_ra=p.unemp_after_ra)/self.elakeindeksi
            p.pension = 0
        p.empstate = 16
        p.tis = self.timestep
        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        p.kansanelake = 0
        p.paid_wage = 0
        p.basis_wage = 0
        p.pinkslip = False
        p.karenssia_jaljella = 0
        p.ove_paid = False
        p.alkanut_ansiosidonnainen = False
        p.tyosuhde = False

    def stay_abroad(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa ulkomailla (16): ei palkkaa eikä etuuksia Suomesta, maksussa oleva työeläke indeksoidaan.
        Karttunut työeläke alkaa alimmassa vanhuuseläkeiässä (ilman lykkäyskorotusta).
        Paluumuutto käsitellään step-funktiossa (move_from_abroad).
        '''
        p.tis += self.timestep
        p.karenssia_jaljella = 0
        p.empstate = 16
        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        if age >= self.min_retirementage and p.pension > 0:
            p.tyoelake_maksussa += self.scale_pension(p.pension,age,scale=False)
            p.pension = 0

    def move_from_abroad(self, p: Person, age: float, has_spouse: bool) -> None:
        '''
        Paluumuutto. Alle alimman vanhuuseläkeiän palaava työkyvyttömyyseläkkeen saaja palaa tilaan 3, muut arvotaan
        maahanmuuttajien lähtötilajakaumasta (get_immigrant_initial_weights_v12). Vanhuuseläkeiän täyttänyt
        siirtyy vanhuuseläkkeelle (tila 2); kansaneläke lasketaan uudelleen (FIXME: asumisaikaan suhteuttaminen puuttuu).
        Päivittää henkilön p paikallaan.
        '''
        p.tis = 0
        if age >= self.min_retirementage:
            if p.tyoelake_maksussa > 0 and p.pension <= 0: # eläke on jo maksussa
                p.empstate = 2
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
                if self.include_kansanelake:
                    p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa/12,1-has_spouse)*12*self.asumisaika_kerroin(p,age)
                p.tis = self.timestep
                p.until_student,p.until_outsider = 100,100
            else:
                self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif p.tyoelake_maksussa > 0: # työkyvyttömyyseläkkeellä ulkomaille muuttanut
            p.empstate = 3
            p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
            if self.include_kansanelake:
                p.kansanelake = self.ben.laske_kansanelake(age,p.tyoelake_maksussa/12,1-has_spouse,disability=True)*12*self.asumisaika_kerroin(p,age,disability=True)
            p.tis = self.timestep
        else:
            state = self.rng_choice(np.array([13,0,1,10,3,11,12],dtype=int),self.rates.get_immigrant_initial_weights_v12(age))
            if state in {0,13}:
                self.move_to_unemp(p, age, has_spouse, eroamiskarenssi=False) # maahanmuuttaja: ei työtä, josta erota
            elif state == 1:
                self.move_to_fulltime(p, age)
            elif state == 10:
                self.move_to_parttime(p, age)
            elif state == 12:
                self.move_to_student(p, age)
            else:
                self.move_to_outsider(p, age, has_spouse)
        p.moved = True

    def move_to_kht(self, p: Person, age: float) -> None:
        '''
        Siirtymä kotihoidontuelle. Työsuhde säilyy lähtötilasta (työsuhteessa: hoitovapaa).
        Päivittää henkilön p paikallaan.
        '''
        self.update_tyosuhde(p) # lähtötilan mukaan
        p.empstate = 7 # kotihoidontuelle
        p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
        p.pinkslip = False # karenssi jos siirtyy työttömäksi
        p.paid_wage=0
        p.basis_wage=0

        p.tis = self.timestep


    def move_to_fatherleave(self, p: Person, age: float) -> None:
        '''
        Siirtymä isyysvapaalle
        Päivittää henkilön p paikallaan.
        '''

        #self.infostate_add_child(age) # only for the mother
        self.update_tyosuhde(p) # lähtötilan mukaan; ilman työsuhdetta ei palkkaa vapaan alussa
        p.empstate = 6 # isyysvapaa
        p.tis = 0
        p.basis_wage = self.infostate.comp_svpaivaraha_1v(self.infostate.person(p.is_spouse))
        p.paid_wage,pt_factor,_ = self.get_paid_wage(0,p.empstate,0,p.old_paid_wage,0,tyosuhde=p.tyosuhde)
        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        p.tis += self.timestep
        p.pinkslip = False # karenssi jos siirtyy työttömäksi
        p.paid_wage=0


    def move_to_motherleave(self, p: Person, age: float) -> None:
        '''
        Siirtymä äitiysvapaalle

        Työsuhde (p.tyosuhde) säilyy lähtötilasta; ilman työsuhdetta ei palkkaa vapaan alussa.
        Päivittää henkilön p paikallaan.
        '''
        self.update_tyosuhde(p) # lähtötilan mukaan
        p.empstate = 5 # äitiysvapaa
        p.tis = 0
        p.basis_wage = self.infostate.comp_svpaivaraha_1v(self.infostate.person(p.is_spouse))
        p.paid_wage,pt_factor,_ = self.get_paid_wage(0,p.empstate,0,p.old_paid_wage,0,tyosuhde=p.tyosuhde)
        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        p.tis += self.timestep
        p.pinkslip = False # karenssi jos siirtyy työttömäksi


    def under_unemp_ft_reemp_rate(self,intage: int,g: int,career: float,s: float):
        '''
        Onnistuuko työttömän työllistyminen kokoaikatyöhön: ikä- ja ryhmäkohtainen todennäköisyys + työurabonus.
        '''
        vrt = self.unemp_reemp_ft_prob[intage,g]
        if intage<50:
            if career>2.0 and career<=15.0:
                vrt += 0.04            
            elif career>15.0:
                vrt += 0.08
        elif intage<60:
            if career>10.0:
                vrt += 0.04
        else:
            if career>20.0:
                vrt += 0.02

        if s<vrt:
            return True
        else:
            return False

    def under_unemp_pt_reemp_rate(self,intage: int,g: int,career: float,s: float):
        '''
        Onnistuuko työttömän työllistyminen osa-aikatyöhön: ikä- ja ryhmäkohtainen todennäköisyys + työurabonus.
        '''
        vrt = self.unemp_reemp_pt_prob[intage,g]
        if intage<25:
            if career>1.0 and career<=5.0:
                vrt += 0.05            
            elif career>5.0:
                vrt += 0.10
        elif intage<55:
            if career>2.0 and career<=15.0:
                vrt += 0.05            
            elif career>15.0:
                vrt += 0.10
        elif intage<65:
            if career>10.0:
                vrt += 0.05
        else:
            if career>20.0:
                vrt += 0.05

        if s<vrt:
            return True
        else:
            return False


    def stay_unemployed(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa työtön (0)
        '''
        p.tis += self.timestep
        p.karenssia_jaljella = max(0,p.karenssia_jaljella-self.timestep)

        # if the aim is to be employed, there is a definite age-dependent probability that a person is reemployed
        if  self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif action in {3,4}: # toiminto 2 ei vie työhön (kotihoidontuki, pysyy, OVE tai eläke) -> ei työllistymisarvontaa
                if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if action == 2 and age < self.min_retirementage and children_under3 < 1 and (not p.ove_paid) and age >= self.min_ove_age:
            self.move_to_ove(p, age) # OVE työttömänä; henkilö pysyy tilassaan (alla)

        if age >= self.max_unemploymentbenefitage:
            # karttuma vanhan palkan mukaan myös tässä
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif action == 0 or (action == 2 and age < self.min_retirementage and children_under3 <1):
            p.empstate = 0 # unchanged

            if self.porrasta_toe:
                oldtoe = self.infostate.comp_oldtoe(p.hist)
            else:
                oldtoe=0

            #if action == 5 and (not ove_paid) and (age >= self.min_ove_age):
            #    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

            kesto=p.used_unemp_benefit
            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi

            if not self.paivarahapaivia_jaljella(kesto,p.tyoura,age,p.toe58,oldtoe):
                if self.include_putki and age >= self.min_tyottputki_ika and p.tyoura >= self.tyohistoria_tyottputki:
                    p.empstate = 4 # siirto lisäpäiville
                    p.used_unemp_benefit += self.timestep
                else:
                    p.empstate = 13 # siirto työmarkkinatuelle
                    p.alkanut_ansiosidonnainen=False
            else:
                p.used_unemp_benefit += self.timestep # sic!

            if age >= self.min_retirementage:
                p.unemp_after_ra += self.timestep

        elif action == 1: # kokoaikatyö
            self.move_to_fulltime(p, age)
        elif action == 3: # osatyö 50%
            self.move_to_parttime(p, age)
        elif action == 2:
            if age >= self.min_retirementage: # ve
                self.move_to_retirement(p, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            elif children_under3>0:
                self.move_to_kht(p, age)
            # else stay
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                self.move_to_oa_parttime(p, p.wage, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            else:
                # no ove here to keep code simple
                self.move_to_parttime(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            raise ValueError('stay_unemployed')


    def stay_tyomarkkinatuki(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa työmarkkinatuki (13)
        '''
        p.tis += self.timestep
        p.karenssia_jaljella = max(0,p.karenssia_jaljella-self.timestep)

        if  self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif action in {3,4}: # toiminto 2 ei vie työhön (kotihoidontuki, pysyy, OVE tai eläke) -> ei työllistymisarvontaa
                if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if action == 2 and age < self.min_retirementage and children_under3 < 1 and (not p.ove_paid) and age >= self.min_ove_age:
            self.move_to_ove(p, age) # OVE työttömänä; henkilö pysyy tilassaan (alla)

        if age >= self.max_unemploymentbenefitage:
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif action == 0 or (action == 2 and age < self.min_retirementage and children_under3 <1):
            p.empstate = 13 # unchanged

            #if action == 5 and (not ove_paid) and (age >= self.min_ove_age):
            #    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi

            if age >= self.min_retirementage:
                p.unemp_after_ra += self.timestep

        elif action == 1: #
            self.move_to_fulltime(p, age)
        elif action == 3: # osatyö 50%
            self.move_to_parttime(p, age)
        elif action == 2:
            if age >= self.min_retirementage: # ve
                self.move_to_retirement(p, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            elif children_under3>0:
                self.move_to_kht(p, age)
            # else stay
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                self.move_to_oa_parttime(p, p.wage, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            else:
                self.move_to_parttime(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            raise ValueError('stay_tyomarkkinatuki')


    def stay_pipeline(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa työttämyysputki (4)
        '''
        p.tis += self.timestep
        #karenssia_jaljella=0


        if self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif action in {3,4}: # toiminto 2 ei vie työhön (kotihoidontuki, pysyy, OVE tai eläke) -> ei työllistymisarvontaa
                if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if age >= self.max_unemploymentbenefitage:
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif action == 0: # or action == 5:
            p.empstate  = 4 # unchanged

            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
            p.used_unemp_benefit += self.timestep
            if age >= self.min_retirementage:
                p.unemp_after_ra += self.timestep
        elif action == 1:
            self.move_to_fulltime(p, age)
        elif action == 3:
            self.move_to_parttime(p, age)
        elif action==2:
            if age >= min(self.min_retirementage_putki,self.min_retirementage): # lisäpäivien eläkeikä tai alin vanhuuseläkeikä
                if age < self.min_retirementage:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=False, has_spouse=has_spouse)
                else:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
                p.pinkslip = False
            else:
                # stay in state, but get ove
                p.empstate  = 4 # unchanged

                if (not p.ove_paid) and (age >= self.min_ove_age):
                    self.move_to_ove(p, age)

                p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
                p.used_unemp_benefit += self.timestep
                if age >= self.min_retirementage:
                    p.unemp_after_ra += self.timestep
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                self.move_to_oa_parttime(p, p.wage, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            else:
                # no ove here to keep code simple
                self.move_to_parttime(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            print('error 1: ',action)


    def pinkslip_prob(self,g: int,intage: int,prefnoise: float,fulltime: int) -> float:
        '''
        Irtisanomistodennäköisyys neljännekselle, skaalattuna prefnoisella:
        suurempi prefnoise (työ mieluisampaa) -> pienempi irtisanomisriski.
        '''
        scale = math.exp(-self.pinkslip_prefnoise_beta*prefnoise)
        return min(1.0,self.pinkslip_intensity[g,intage,fulltime]*scale)

    def stay_fulltime(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa töissä (1)
        '''
        p.tis += self.timestep
        
        # karenssi kuluu töissä
        p.karenssia_jaljella = max(0,p.karenssia_jaljella-self.timestep)

        if sattuma[1]<self.pinkslip_prob(p.g,intage,p.prefnoise,1):
            if age<self.min_retirementage:
                p.pinkslip = True
                action = 1 # unemp
            else:
                p.pinkslip = True # irtisanottu, siirtyy vanhuuseläkkeelle (kuten osa-aika- ja ve+työ-tiloissa)
                action = 2 # ve
        else:
            p.pinkslip = False

        #if action == 3: # or (action == 4 and age < self.min_ove_age):
        #    if sattuma[7]>self.fulltime_pt_prob and self.randomness:
        #        action = 0
        if action == 0 or (action == 4 and age < self.min_retirementage and children_under3 < 1):
            p.empstate = 1 # unchanged
            p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
            p.tyoura += self.timestep
        elif action == 1: # työttömäksi
            self.move_to_unemp(p, age, bool(has_spouse), tulee_tyosta=True)
        elif action == 3: # osatyö
            self.move_to_parttime(p, age)
        elif action==2:
            if age >= self.min_retirementage:
                self.move_to_retirement(p, age, p.unemp_after_ra, has_spouse=has_spouse, all_acc=True, scale_acc=True)
            else:
                if (not p.ove_paid) and (age >= self.min_ove_age):
                    self.move_to_ove(p, age)

                p.empstate = 1 # unchanged
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
                p.tyoura += self.timestep
        elif action == 4: # ve / ove
            if age >= self.min_retirementage:
                self.move_to_oa_fulltime(p, p.wage, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            elif children_under3>0:
                self.move_to_kht(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            print('error 12')


    def stay_disabled(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa työkyvytön (4)
        '''
        p.tis += self.timestep
        p.karenssia_jaljella = 0
        if age >= self.min_retirementage:
            p.empstate = 3 # ve
        else:
            p.empstate = 3 # unchanged

        p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi

        if math.isclose(p.tis,5.0) and age<55.0:
            # kertakorotus
            if age<31:
                korotus = 1.25
            else:
                korotus = 1.25-0.01*max(0,age-31.0)
            p.tyoelake_maksussa = p.tyoelake_maksussa*korotus

        if p.pension>0:
            if age >= self.max_retirementage:
                p.tyoelake_maksussa = p.tyoelake_maksussa+self.scale_pension(p.pension,age,scale=False)/self.elakeindeksi
                p.pension = 0

        #wage=0
        p.kansanelake = p.kansanelake*self.kelaindeksi


    def stay_retired(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa vanhuuseläke (2)
        '''
        p.karenssia_jaljella=0
        #if age >= self.min_retirementage: # ve
        p.tis += self.timestep

        if self.randomness and self.unemp_limit_reemp:
            if (action in {1,2}):
                if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g] and self.randomness:
                    action = 0
            elif (action in {3,4}):
                if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g] and self.randomness:
                    if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 1
                    else:
                        action = 0

        if age >= self.max_retirementage and p.pension>0:
            p.empstate = 2 # unchanged
            p.tyoelake_maksussa = p.tyoelake_maksussa+self.scale_pension(p.pension,age,scale=False,unemp_after_ra=p.unemp_after_ra)/self.elakeindeksi
            p.pension = 0
            p.kansanelake = p.kansanelake 

        if action == 0:
            p.empstate = 2 # unchanged
            p.tyoelake_maksussa = self.elakeindeksi*p.tyoelake_maksussa
            p.kansanelake = p.kansanelake * self.kelaindeksi
        elif action in (1,2):
            self.move_to_oa_parttime(p, p.wage, age, 0, scale_acc=False, has_spouse=has_spouse)
        elif action in (3,4):
            self.move_to_oa_fulltime(p, p.wage, age, 0, scale_acc=False, has_spouse=has_spouse)
        elif action == 11:
            self.move_to_retdisab(p, age)
        else:
            print('error 221, action {} age {}'.format(action,age))


    def stay_motherleave(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa äitiysvapaa (5).

        Vapaan päättyessä työsuhteessa oleva (p.tyosuhde) voi palata suoraan työhön. Ilman työsuhdetta
        työllistyminen onnistuu työttömien työllistymistodennäköisyydellä (unemp_limit_reemp), muuten
        henkilö siirtyy työttömäksi ilman karenssia.
        Toiminnot vapaan päättyessä: 0 ja 1 kokoaikatyöhön (työsuhteessa omaan työhön, muuten työnhaku),
        2 työttömäksi (työsuhteesta eroaminen: karenssi), 3 kotihoidontuelle, 4 osa-aikatyöhön.
        '''
        #exit_prb=np.random.uniform(0,80_000)
        #p.karenssia_jaljella=0
        if p.tis >= self.aitiysvapaa_kesto or sattuma[5] < self.aitiysvapaa_pois:
            if p.tis >= self.aitiysvapaa_kesto and sattuma[7] < self.nainen_jatkaa_kotihoidontuelle:
                action = 3

            # toiminto 0 vapaan päättyessä kuten kotihoidontuella: työsuhteessa paluu omaan työhön kokoaikaisesti,
            # ilman työsuhdetta työnhaku (kokoaikatyö -> osa-aikatyö -> työttömäksi, arvonta alla)
            if action == 0:
                action = 1

            # ei työpaikkaa, johon palata -> työllistyminen kuten työttömällä; jos ei onnistu, työttömäksi (action 0)
            ei_tyosuhdetta = not p.tyosuhde
            if ei_tyosuhdetta and self.unemp_limit_reemp and self.randomness:
                if action == 1:
                    if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[8]):
                        action = 4 if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[8]) else 0
                elif action == 4:
                    if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[8]):
                        action = 0

            p.until_outsider = self.comp_time_to_outsider(5,age,p.g,has_spouse,prefnoise=p.prefnoise) # state 5 is not 11
            p.until_student = self.comp_time_to_study(5,age,p.g)

            p.pinkslip = False # karenssi, jos eroaa
            if action in (0,2): # 0: työnhaku ei onnistunut, 2: työttömäksi (työsuhteesta eroaminen)
                self.move_to_unemp(p, age, has_spouse, eroamiskarenssi=not ei_tyosuhdetta) # ei työpaikkaa, josta erota -> ei eroamisen karenssia
            elif action == 1: #
                self.move_to_fulltime(p, age)
            elif action == 3: #
                self.move_to_kht(p, age)
            elif action == 4:
                self.move_to_parttime(p, age)
            elif action == 11: # tk
                self.move_to_disab(p, age, has_spouse, children_under18)
                p.pinkslip = False
            else:
                print('Error 21')
        else:
            p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
            p.tis += self.timestep


    def stay_fatherleave(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa isyysvapaa (6). Vapaan päättyessä työsuhteessa oleva voi palata suoraan työhön;
        ilman työsuhdetta työllistyminen kuten äitiysvapaalla (työttömien todennäköisyydet, ei karenssia).
        Toiminnot vapaan päättyessä kuten äitiysvapaalla (stay_motherleave).
        '''
        #p.karenssia_jaljella=0
        if p.tis >= self.isyysvapaa_kesto:
            p.until_outsider = self.comp_time_to_outsider(6,age,p.g,has_spouse,prefnoise=p.prefnoise) # state 6 is not 11
            p.until_student = self.comp_time_to_study(0,age,p.g)

            if sattuma[7]<self.mies_jatkaa_kotihoidontuelle:
                action = 3

            # toiminto 0 vapaan päättyessä kuten kotihoidontuella: työsuhteessa paluu omaan työhön kokoaikaisesti,
            # ilman työsuhdetta työnhaku (kokoaikatyö -> osa-aikatyö -> työttömäksi, arvonta alla)
            if action == 0:
                action = 1

            # ei työpaikkaa, johon palata -> työllistyminen kuten työttömällä; jos ei onnistu, työttömäksi (action 0)
            ei_tyosuhdetta = not p.tyosuhde
            if ei_tyosuhdetta and self.unemp_limit_reemp and self.randomness:
                if action == 1:
                    if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[8]):
                        action = 4 if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[8]) else 0
                elif action == 4:
                    if not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[8]):
                        action = 0

            p.pinkslip = False # karenssi, jos eroaa
            if action in (0,2): # 0: työnhaku ei onnistunut, 2: työttömäksi (työsuhteesta eroaminen)
                self.move_to_unemp(p, age, bool(has_spouse), eroamiskarenssi=not ei_tyosuhdetta) # ei työpaikkaa, josta erota -> ei eroamisen karenssia
            elif action == 1: #
                # ei vaikutusta palkkaan
                self.move_to_fulltime(p, age)
            elif action == 3: #
                self.move_to_kht(p, age)
            elif action == 4:
                self.move_to_parttime(p, age)
            elif action == 11: # tk
                self.move_to_disab(p, age, bool(has_spouse), children_under18)
            else:
                print('Error 23')
        else:
            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
            p.tis += self.timestep


    def stay_kht(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa kotihoidontuki (7).

        Työsuhteessa oleva (hoitovapaa) palaa suoraan työhön. Ilman työsuhdetta työllistyminen onnistuu
        työttömien työllistymistodennäköisyydellä, muuten henkilö siirtyy työttömäksi ilman karenssia.
        Työttömäksi jääminen työsuhteesta on työstä eroamista (karenssi).

        Kun kotihoidontuki päättyy (yli kht_kesto tai ei alle 3-vuotiaita) ja henkilö yrittää jäädä tuelle
        (toiminto 0), siirtymä määräytyy työsuhteen (tilavektorin tyosuhde) mukaan: työsuhteessa oleva palaa
        omaan työhönsä kokoaikatyöhön, ilman työsuhdetta hakee kokoaikatyötä, sitten osa-aikatyötä työttömien
        todennäköisyyksillä, ja muuten jää työttömäksi. Osa-aikatyöhön paluun voi valita toiminnolla 3.
        '''

        # karenssi ei kulu kotihoidontuella
        #p.karenssia_jaljella = max(0,p.karenssia_jaljella-self.timestep)

        if (action == 0) and (p.tis>self.kht_kesto or children_under3<1) and not self.perustulo: # etuus loppuu, yritys jäädä etuudelle
            # työsuhteessa: hoitovapaalta omaan työhön kokoaikaisesti; ilman työsuhdetta työnhaku:
            # kokoaikatyö -> osa-aikatyö -> työttömäksi (arvonta alla)
            action = 2

        ei_tyosuhdetta = not p.tyosuhde
        pakotettu = False # työllistyminen ei onnistunut -> työttömäksi ilman karenssia
        if ei_tyosuhdetta and self.unemp_limit_reemp and self.randomness and action in {2,3}:
            if action == 2:
                if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                    if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                        action = 3
                    else:
                        action,pakotettu = 1,True
            elif not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                action,pakotettu = 1,True

        if age >= self.min_retirementage: # ve
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif (action == 0) and ((p.tis <= self.kht_kesto and children_under3>0) or (self.perustulo and children_under18>0)): # jos perustulo, ei aikarajoitetta
            p.empstate = 7 # stay
            p.tis += self.timestep
            p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        elif action in (1,4): #
            p.pinkslip = False # karenssia
            self.move_to_unemp(p, age, bool(has_spouse), eroamiskarenssi=not (ei_tyosuhdetta or pakotettu)) # ei työpaikkaa, josta erota -> ei eroamisen karenssia
        elif action == 2: # töihin
            self.move_to_fulltime(p, age)
        elif action == 3: # osa-aikatöihin
            self.move_to_parttime(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            print('Error 25')


    def stay_student(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa opiskelija (12)
        '''

        p.pinkslip = False # karenssia
        #karenssia_jaljella=0
        p.humancapital += self.timestep

        if age >= self.min_retirementage:
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
            p.unempwage_basis,p.alkanut_ansiosidonnainen=0,False
        elif action == 11: # tk-ajastin laukesi: sairauspäivärahalle heti, ei vasta opiskelujakson päättyessä
            p.until_student = self.comp_time_to_study(0,age,p.g)
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            # after at most 10 years, move out of being a student
            if p.until_student > 0 and p.tis < 10:
                p.empstate = 12 # unchanged
                p.tis += self.timestep
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
            else:
                if (action == 0) and self.unemp_limit_reemp: # and intage<40:
                    if sattuma[7] > self.student_reemp_ft_prob[intage,p.g] and self.randomness:
                        if sattuma[7] < self.student_reemp_pt_prob[intage,p.g]:
                            action = 3
                        else:
                            action = 2
                    else:
                        action = 0
                elif (action in {3,4,5}) and self.unemp_limit_reemp: # and intage<40:
                    if sattuma[7]>self.student_reemp_pt_prob[intage,p.g] and self.randomness:
                        action = 2

                p.until_student = self.comp_time_to_study(0,age,p.g) # state 0 is not state 11
                if action == 0: #
                    self.move_to_fulltime(p, age)
                elif action == 1: #
                    if children_under3>0:
                        self.move_to_kht(p, age)
                    else:
                        self.move_to_unemp(p, age, bool(has_spouse), estäväetuus=True, eroamiskarenssi=False) # opiskelija: ei työtä, josta erota
                elif action == 2:
                    self.move_to_unemp(p, age, bool(has_spouse), estäväetuus=True, eroamiskarenssi=False)
                elif action in (3,4,5):
                    self.move_to_parttime(p, age)
                elif action == 11: # tk
                    self.move_to_disab(p, age, has_spouse, children_under18)
                else:
                    print('error 29: ',action)


    def stay_oa_parttime(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa ve+(osa-aikatyö) (0)
        '''

        p.karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_prob(p.g,intage,p.prefnoise,0):
            action = 4 # ve:lle
            p.pinkslip = True

        if (action in {2,3}) and self.unemp_limit_reemp:
            if sattuma[7]>self.parttime_fullemp_prob[intage,p.g] and self.randomness: # FIXME
                action = 0

        if action == 0: # jatkaa osa-aikatöissä, ei voi saada työttämyyspäivärahaa
            p.empstate = 8 # unchanged
            p.tis += self.timestep
            p.tyoelake_maksussa = self.elakeindeksi * p.tyoelake_maksussa
            p.kansanelake = p.kansanelake * self.kelaindeksi
        elif action in (2,3): # jatkaa täysin töissä, ei voi saada työttämyyspäivärahaa
            self.move_to_oa_fulltime(p, p.wage, age, 0, scale_acc=False, has_spouse=has_spouse)
        elif action in (1,4): # eläkkeelle, eläkeaikana karttunutta eläkettä ei vielä maksuun
            self.move_to_retirement(p, age, 0, all_acc=False, scale_acc=False, has_spouse=has_spouse)
        elif action == 11:
            # no more working, move to "disab" with no change in paid_pension
            self.move_to_retdisab(p, age)
        else:
            print('error 14, action {} age {}'.format(action,age))


    def stay_oa_fulltime(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa ve+työ (9)
        '''

        p.karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_prob(p.g,intage,p.prefnoise,1):
            action = 4 # ve:lle
            p.pinkslip = True

        if action == 0: # jatkaa töissä, ei voi saada työttämyyspäivärahaa
            p.empstate = 9 # unchanged
            p.tis += self.timestep
            p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi
            p.kansanelake = p.kansanelake * self.kelaindeksi
        elif action in (1,2): # jatkaa osa-aikatöissä, ei voi saada työttämyyspäivärahaa
            self.move_to_oa_parttime(p, p.wage, age, 0, scale_acc=False, has_spouse=has_spouse)
        elif action in (3,4): # eläkkeelle, eläkeaikana karttunutta eläkettä ei vielä maksuun
            self.move_to_retirement(p, age, 0, all_acc=False, scale_acc=False, has_spouse=has_spouse)
        elif action == 11:
            # no more working, move to "disab" with no change in paid_pension
            self.move_to_retdisab(p, age)
        else:
            print('error 14, action {} age {}'.format(action,age))


    def stay_parttime(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa osa-aikatyö (0)
        '''

        p.tis += self.timestep

        # karenssi kuluu töissä
        p.karenssia_jaljella = max(0,p.karenssia_jaljella-self.timestep)
        #p.karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_prob(p.g,intage,p.prefnoise,0):
            if age<self.min_retirementage:
                action=1 # unemp
                p.pinkslip = True
            else:
                action=2 # ve
                p.pinkslip = True
        else:
            p.pinkslip = False

        if action == 3: # or (action == 4 and age<self.min_retirementage):
            if sattuma[7]>self.parttime_fullemp_prob[intage,p.g] and self.randomness:
                action = 0

        if action == 0 or (action == 4 and age < self.min_retirementage and children_under3 < 1):
            p.empstate = 10 # unchanged
            p.tyoura += self.timestep
            p.tyoelake_maksussa=p.tyoelake_maksussa*self.elakeindeksi
        elif action == 1: # työttömäksi
            self.move_to_unemp(p, age, bool(has_spouse), tulee_tyosta=True)
        elif action == 3:
            self.move_to_fulltime(p, age)
        elif action == 2:
            if age >= self.min_retirementage:
                self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
            else:
                if (not p.ove_paid) and (age >= self.min_ove_age):
                    self.move_to_ove(p, age)

                p.empstate = 10 # unchanged
                p.tyoura += self.timestep
                p.tyoelake_maksussa = p.tyoelake_maksussa*self.elakeindeksi
        elif action == 4: # move to oa_work or kht, depending on age and children
            if age >= self.min_retirementage:
                self.move_to_oa_parttime(p, p.wage, age, p.unemp_after_ra, scale_acc=True, has_spouse=has_spouse)
            elif children_under3>0:
                self.move_to_kht(p, age)
        elif action == 11: # tk
            self.move_to_disab(p, age, has_spouse, children_under18)
        else:
            print('error 12')


    def stay_outsider(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy tilassa työvoiman ulkopuolella (11)
        '''
        # karenssi ei kulu outsiderina
        #p.karenssia_jaljella=0

        if age >= 75: #self.max_retirementage:
            self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
        elif action == 11 and age < self.min_retirementage: # tk-ajastin laukesi: sairauspäivärahalle heti, ei vasta jakson päättyessä
            p.until_outsider = self.comp_time_to_outsider(0,age,p.g,has_spouse,prefnoise=p.prefnoise)
            p.until_student = self.comp_time_to_study(0,age,p.g)
            self.move_to_disab(p, age, has_spouse, children_under18)
        elif p.until_outsider > 0.0 and age < self.min_retirementage: # eläkeiässä päätös (eläkkeelle) jakson kestosta riippumatta
            p.tis += self.timestep
            p.empstate = 11 # unchanged
            p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi
        else:
            p.until_outsider = self.comp_time_to_outsider(0,age,p.g,has_spouse,prefnoise=p.prefnoise) # state 0 is not 11
            p.until_student = self.comp_time_to_study(0,age,p.g)

            if (action in {0,1}) and self.unemp_limit_reemp:
                if sattuma[7]>self.unemp_reemp_ft_prob[intage,p.g] and self.randomness:
                    if sattuma[7]<self.unemp_reemp_pt_prob[intage,p.g] and action == 1:
                        action = 4
                    else:
                        action = 2
            elif (action in {4,5}) and self.unemp_limit_reemp:
                if sattuma[7]>self.unemp_reemp_pt_prob[intage,p.g] and self.randomness:
                    action = 2

            if action in (0,1): #
                if age < self.min_retirementage - 1.0:
                    self.move_to_fulltime(p, age)
                else:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse, early=True)
            elif action == 3:
                if children_under3>0:
                    self.move_to_kht(p, age)
                else:
                    if age < self.min_retirementage: 
                        self.move_to_unemp(p, age, has_spouse, eroamiskarenssi=False) # työvoiman ulkopuolelta: ei työtä, josta erota
                    else:
                        self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse, early=True)
            elif action == 2: #
                if age < self.min_retirementage: 
                    self.move_to_unemp(p, age, has_spouse, eroamiskarenssi=False) # kuten toiminto 3 ilman lapsia
                else:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse, early=True)
            elif action in (4,5): #
                if age < self.min_retirementage:
                    self.move_to_parttime(p, age)
                else:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse, early=True)
            elif action == 11: # tk
                if age < self.min_retirementage: #self.max_retirementage:
                    self.move_to_disab(p, age, has_spouse, children_under18)
                else:
                    self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
            else:
                print('error 19: ',action)


    def stay_svpaivaraha(self,p: Person,action: int,age: float,sattuma,intage: int,children_under3: int,children_under18: int,has_spouse: bool) -> None:
        '''
        Pysy sairauspäivärahalla (14); p.tyosuhde kertoo, onko työpaikka, johon palata.

        Jakso päättyy 3 kk (osuus svpaivaraha_short3m) tai vuoden kuluttua. Vuoden jälkeen osa siirtyy
        työkyvyttömyyseläkkeelle, muut valitsevat kokoaikatyön (0), osa-aikatyön (1) tai työttömyyden (2-4).
        Työsuhteesta työhön paluu onnistuu todennäköisyydellä sv_tyohon_paluu_lyhyt/pitka; jos ei, henkilö
        jää työttömäksi irtisanottuna (ei karenssia). Ilman työsuhdetta työllistyminen on kuin työttömällä,
        eikä työttömäksi jäämisestä seuraa karenssia, koska työsuhdetta ei ole.
        Oma-aloitteinen työttömäksi jääminen työsuhteesta on työstä eroamista (karenssi, jos ei irtisanottu).
        '''
        #  karenssia_jaljella=0

        if p.tis<0.3:
           if sattuma[8]<self.svpaivaraha_short3m[intage,p.g]: #0.5:
               exit=True
           else:
               exit=False
        else:
           exit=False

        if age >= self.max_svbenefitage and age >= self.min_retirementage:
                self.move_to_disab_state(p, age, has_spouse, children_under18)
        elif p.tis<1.0 and not exit:
            if age >= self.max_svbenefitage and action==1:
                self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
            else:
                p.tis += self.timestep # employment_status (14) ennallaan
                p.tyoelake_maksussa = p.tyoelake_maksussa * self.elakeindeksi
        else:
            if (not exit and sattuma[5]<self.svpaivaraha_disabilityrate[intage,p.g]) or action == 11:
                self.move_to_disab_state(p, age, has_spouse, children_under18)
            else:
                p.until_outsider = self.comp_time_to_outsider(14,age,p.g,has_spouse,prefnoise=p.prefnoise) # state 0 is not 11
                p.until_student = self.comp_time_to_study(0,age,p.g)

                tyosuhde = p.tyosuhde # oma työpaikka, johon palata
                pakotettu = False # työhön paluu tai työllistyminen ei onnistunut -> työttömäksi ilman karenssia
                if self.unemp_limit_reemp and self.randomness and action in {0,1}:
                    if tyosuhde:
                        paluu = self.sv_tyohon_paluu_lyhyt if exit else self.sv_tyohon_paluu_pitka
                        if sattuma[7] >= paluu:
                            action,pakotettu,p.pinkslip = 2,True,True # työsuhde päättyi sairauden aikana
                    elif action == 0:
                        if not self.under_unemp_ft_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                            if self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                                action = 1
                            else:
                                action,pakotettu = 2,True
                    elif not self.under_unemp_pt_reemp_rate(intage,p.g,p.tyoura,sattuma[7]):
                        action,pakotettu = 2,True

                if action == 0: #
                    self.move_to_fulltime(p, age)
                elif action == 3:
                    if age >= self.min_retirementage:
                        self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
                    elif children_under3>0:
                        self.move_to_kht(p, age)
                    else:
                        #pinkslip = True  # ei karenssia
                        self.move_to_unemp(p, age, has_spouse, tulee_tyosta=tyosuhde, eroamiskarenssi=tyosuhde and not pakotettu)
                elif action == 2: #
                    #pinkslip = True  # ei karenssia
                    self.move_to_unemp(p, age, has_spouse, tulee_tyosta=tyosuhde, eroamiskarenssi=tyosuhde and not pakotettu)
                elif action == 4:
                    if age >= self.min_retirementage:
                        self.move_to_retirement(p, age, p.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=has_spouse)
                    else:
                        #pinkslip = True # ei karenssia
                        self.move_to_unemp(p, age, has_spouse, tulee_tyosta=tyosuhde, eroamiskarenssi=tyosuhde and not pakotettu)
                elif action == 1: #
                    self.move_to_parttime(p, age)
                else:
                    print('error 19: ',action)
                p.until_disab = self.comp_until_disab(p.g,age,p.empstate)


    # tilat, joissa etuuslaskentaan menee maksettu palkka (muissa 0)
    BENEFIT_WAGE_STATES = frozenset({1,5,6,8,9,10,14})
    # tilat, joissa potentiaalinen palkka on maksettu palkka
    BENEFIT_POTWAGE_STATES = frozenset({1,8,9,10})

    def benefit_inputs(self,p: Person,potential_wage: float=0) -> Tuple[float,float,float]:
        '''
        Etuuslaskennan henkilökohtaiset syötteet tilan mukaan: (palkka, etuuden perustepalkka, potentiaalinen palkka).

        Palkka on maksettu palkka työssä, vanhempainvapailla ja sairauspäivärahalla työsuhteesta (14),
        muuten 0. Peruste on ansiopäivärahan perustepalkka työttömyysturvalla (0, 4, 13) ja päivärahan
        perustepalkka vanhempainvapailla ja sairauspäivärahalla (5, 6, 14), muuten 0.
        '''
        e = p.empstate
        if not 0 <= e < self.n_empl:
            print('unknown state',e)
        wage = p.paid_wage if e in self.BENEFIT_WAGE_STATES else 0
        pot_wage = p.paid_wage if e in self.BENEFIT_POTWAGE_STATES else potential_wage
        if e in {0,4,13}:
            benefitbasis = p.unempwage_basis
        elif e in {5,6,14}:
            benefitbasis = p.basis_wage
        else:
            benefitbasis = 0.0
        return wage,benefitbasis,pot_wage

    def get_benefits(self,m: Person,s: Person,age: float,children_under3: int,children_under7: int,children_under18: int,
                     puoliso: int,potential_wage: float=0,potential_spouse_wage: float=0,kassanjasen: bool=False):
        '''
        Kotitalouden nettotulot ja etuudet: päähenkilö m ja puoliso s. Henkilökohtaiset syötteet
        benefit_inputs-funktiosta, laskenta comp_benefits-funktiossa.

        Palauttaa (netto, benq, netto_omat, netto_puoliso).
        '''
        m_ab,s_ab = m.empstate==16,s.empstate==16
        if m_ab or s_ab:
            if m.empstate in {15,16} and s.empstate in {15,16}:
                return self.get_benefits_abroad(m,s,age,children_under3,children_under7,children_under18)
            # sinkku ulkomailla, toinen Suomessa (parit muuttavat yhdessä): Suomessa oleva lasketaan yksin asuvana,
            # ulkomailla olevan tulot kuten get_benefits_abroad-funktiossa
            ab = m if m_ab else s
            poissa = dc_replace(ab,empstate=15,kansanelake=0.0,tyoelake_maksussa=0.0,paid_wage=0.0,basis_wage=0.0,
                                unempwage_basis=0.0,pinkslip=False,karenssia_jaljella=0)
            if m_ab:
                netto,benq,netto_omat,netto_puoliso = self.get_benefits(poissa,s,age,children_under3,children_under7,children_under18,0,
                    potential_wage=0,potential_spouse_wage=potential_spouse_wage,kassanjasen=kassanjasen)
            else:
                netto,benq,netto_omat,netto_puoliso = self.get_benefits(m,poissa,age,children_under3,children_under7,children_under18,0,
                    potential_wage=potential_wage,potential_spouse_wage=0,kassanjasen=kassanjasen)
            self.add_abroad_pension(benq,ab,age,'omat_' if m_ab else 'puoliso_')
            self.set_abroad_netto(benq,m,s,age,children_under3,children_under7,children_under18)
            return netto,benq,netto_omat,netto_puoliso

        wage,benefitbasis,pot_wage = self.benefit_inputs(m,potential_wage)
        puoliso_palkka,spouse_benefitbasis,pot_spouse_wage = self.benefit_inputs(s,potential_spouse_wage)

        netto,benq,netto_omat,netto_puoliso = self.comp_benefits(wage,benefitbasis,m.kansanelake,m.tyoelake_maksussa,m.empstate,m.pt_action,m.tis,
                                children_under3,children_under7,children_under18,age,
                                puoliso,s.empstate,s.pt_action,puoliso_palkka,s.kansanelake,s.tyoelake_maksussa,spouse_benefitbasis,
                                s.tis,m.used_unemp_benefit,s.used_unemp_benefit,
                                m.g,s.g,potential_wage=pot_wage,potential_spouse_wage=pot_spouse_wage,
                                # irtisanottu=1: ei eroamisen karenssia tällä askeleella (toimeentulotuen alennus)
                                irtisanottu=int(not m.eroamiskarenssi),karenssia_jaljella=m.karenssia_jaljella,
                                puoliso_irtisanottu=int(not s.eroamiskarenssi),puoliso_karenssia_jaljella=s.karenssia_jaljella,
                                unempwage_basis=m.unempwage_basis,puoliso_unempwage_basis=s.unempwage_basis,
                                kassanjasen=kassanjasen,unempwage=m.unempwage,puoliso_unempwage=s.unempwage)

        return netto,benq,netto_omat,netto_puoliso

    def get_benefits_abroad(self,m: Person,s: Person,age: float,children_under3: int,children_under7: int,children_under18: int):
        '''
        Ulkomailla asuva kotitalous (kumpikin tiloissa 15 tai 16): ei palkkaa eikä Suomen sosiaaliturvaa.
        Ulkomaille maksettava työeläke verotetaan tavanomaisesti (ben.verotus, kuten Suomessa asuvan eläke).
        Kansaneläkettä ja takuueläkettä ei makseta ulkomaille.

        Eläke ja verot kirjataan henkilön avaimiin (tyoelake, kokoelake, verot, ...), jotta ne sisältyvät
        julkisen talouden summiin; nettotulo (netto) on nolla, koska henkilö ei kuulu Suomessa asuvaan väestöön.
        Nettoeläke on avaimessa tyoelake_ulkomaille_netto.
        '''
        _,benq,_,_ = self.comp_benefits(0,0,0,0,15,0,0,0,0,0,age,0,15,0,0,0,0,0,0,0,0,m.g,s.g)
        for p,alku in ((m,'omat_'),(s,'puoliso_')):
            self.add_abroad_pension(benq,p,age,alku)
        benq['omat_netto'] = 0.0
        benq['puoliso_netto'] = 0.0
        benq['netto'] = 0.0

        self.set_abroad_netto(benq,m,s,age,children_under3,children_under7,children_under18)
        return 0.0,benq,0.0,0.0

    def add_abroad_pension(self,benq: dict,p: Person,age: float,alku: str) -> None:
        '''
        Ulkomaille maksettava työeläke henkilön p avaimiin (alku = 'omat_' tai 'puoliso_') ja julkisen talouden summiin.
        Eläke verotetaan tavanomaisesti; nettoeläke avaimessa tyoelake_ulkomaille_netto.
        '''
        benq[alku+'tyoelake_ulkomaille'] = 0.0
        benq[alku+'tyoelake_ulkomaille_netto'] = 0.0
        if p.empstate != 16 or p.tyoelake_maksussa <= 0:
            return
        te = p.tyoelake_maksussa/12 # kk-tasolla
        pp = self.setup_benefits(0,0,0,0,15,0,0,age,0,0,0,0,alku='')
        netto_e,verot,valtionvero,kunnallisvero,kunnallisveroperuste,valtionveroperuste,ansiotulovahennys,perusvahennys,\
            _,_,_,sairausvakuutusmaksu,_,_,ylevero = self.ben.verotus(0,0,te,0,pp,alku='')
        benq[alku+'tyoelake'] = te
        benq[alku+'elake_maksussa'] = te
        benq[alku+'kokoelake'] = te
        benq[alku+'puhdas_tyoelake'] = te
        if age < self.min_retirementage:
            benq[alku+'tyokyvyttomyyselake'] = te
        else:
            benq[alku+'vanhuuselake'] = te
        benq[alku+'etuustulo_brutto'] = te
        benq[alku+'verot'] = verot
        benq[alku+'verot_vain_elake'] = verot
        benq[alku+'valtionvero'] = valtionvero
        benq[alku+'kunnallisvero'] = kunnallisvero
        benq[alku+'kunnallisveroperuste'] = kunnallisveroperuste
        benq[alku+'valtionveroperuste'] = valtionveroperuste
        benq[alku+'ansiotulovahennys'] = ansiotulovahennys
        benq[alku+'perusvahennys'] = perusvahennys
        benq[alku+'sairausvakuutusmaksu'] = sairausvakuutusmaksu
        benq[alku+'ylevero'] = ylevero
        benq[alku+'kokoelake_netto'] = netto_e
        benq[alku+'tyoelake_ulkomaille'] = te
        benq[alku+'tyoelake_ulkomaille_netto'] = netto_e
        for key in ('verot','valtionvero','kunnallisvero','sairausvakuutusmaksu','ylevero','kokoelake','etuustulo_brutto'):
            benq[key] = benq.get(key,0)+benq[alku+key]

    def set_abroad_netto(self,benq: dict,m: Person,s: Person,age: float,children_under3: int,children_under7: int,children_under18: int) -> None:
        '''
        Ulkomailla olevan hyödyn laskennan nettotulo avaimiin *_netto_ulkomailla (ei Suomen summissa).
        FIXME: sinkun lapset lasketaan varjolaskelmassa kummallekin, jos toinen on Suomessa ja toinen ulkomailla.
        '''
        # hyötyä varten: alle alimman vanhuuseläkeiän ulkomailla ollaan kokoaikatyössä, jonka nettotulo lasketaan kuten
        # Suomessa (palkka p.wage, täysi työaika). Vanhuuseläkkeellä tulona on vain Suomesta maksettava nettotyöeläke.
        # Nämä eivät ole Suomen summissa (avaimet *_netto_ulkomailla).
        if age < self.min_retirementage:
            full = self.parttime_actions[1,1]
            w_m = full*m.wage if m.empstate==16 else 0.0
            w_s = full*s.wage if s.empstate==16 else 0.0
            st_m = 1 if m.empstate==16 else 15
            st_s = 1 if s.empstate==16 else 15
            puoliso = int(m.empstate==16 and s.empstate==16)
            _,_,u_m,u_s = self.comp_benefits(w_m,0,0,0,st_m,1,m.tis,children_under3,children_under7,children_under18,age,
                                             puoliso,st_s,1,w_s,0,0,0,s.tis,0,0,m.g,s.g)
        else:
            u_m = 12*benq.get('omat_tyoelake_ulkomaille_netto',0.0)
            u_s = 12*benq.get('puoliso_tyoelake_ulkomaille_netto',0.0)
        benq['omat_netto_ulkomailla'] = u_m if m.empstate==16 else 0.0
        benq['puoliso_netto_ulkomailla'] = u_s if s.empstate==16 else 0.0

    def abroad_utility_inputs(self,p: Person,age: float,netto: float,benq: dict,alku: str):
        '''
        Hyödyn laskennan syötteet (tila, työaikakerroin, vuotuinen nettotulo). Ulkomailla (16) oleva on alle
        alimman vanhuuseläkeiän kokoaikatyössä (tila 1, täysi työaika) ja sen jälkeen vanhuuseläkkeellä (tila 2);
        nettotulo get_benefits_abroad-funktion avaimesta *_netto_ulkomailla. Muuten henkilön omat tiedot.
        '''
        if p.empstate != 16:
            return p.empstate,p.pt_factor,netto
        u_netto = max(1.0,benq.get(alku+'netto_ulkomailla',0.0)) # log-hyöty: ei nollatuloa
        if age < self.min_retirementage:
            return 1,self.parttime_actions[1,1],u_netto
        return 2,0.0,u_netto

    def pension_accrual(self,age: float,wage: float,pension: float,state: int=1,ove_paid: bool=False):
        '''
        Eläkkeen karttumisrutiini
        '''
        if age>=53 and age<63:
            acc = self.acc_over_52
        else:
            acc = self.acc

        if state in {0,4}:
            acc = self.acc_unemp

            if ove_paid>0:
                acc=0

            if age<self.min_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else: # muuten ei karttumaa
                pension = pension*self.palkkakerroin
        elif state in {1,10}:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else:
                pension = pension*self.palkkakerroin
        elif state in {5,6}:
            acc = self.acc_family

            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*max(wage,self.accbasis_kht)
            else:
                pension = pension*self.palkkakerroin
        elif state == 7:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*self.accbasis_kht
            else:
                pension = pension*self.palkkakerroin
        elif state in {14}:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage*self.acc_sv
            else:
                pension = pension*self.palkkakerroin
        elif state in {8,9}:
            acc = self.acc # ei korotettua
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else:
                pension = pension*self.palkkakerroin
        elif state == 13: # tm-tuki
            pension=pension*self.palkkakerroin # ei karttumaa!
        else: # 2,3,11,12,14,15 # ei karttumaa
            pension = pension*self.palkkakerroin # vastainen eläke, ei alkanut, ei karttumaa

        return pension

    def update_pension_accrual(self,pension: float,age: float,paid_wage: float,old_paid_wage: float,employment_status: int,unempwage_basis: float,ove_paid: bool,basis_wage: float):
        '''
        Päivitä eläke kertymä
        '''
        if employment_status==0:
            pension = self.pension_accrual(age,unempwage_basis,pension,state=4,ove_paid=ove_paid)
        elif employment_status==1:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==2:
            pension = pension*self.palkkakerroin
        elif employment_status==3:
            pension = pension*self.palkkakerroin
        elif employment_status==4:
            pension = self.pension_accrual(age,unempwage_basis,pension,state=4,ove_paid=ove_paid)
        elif employment_status in (5, 6):
            pension = self.pension_accrual(age, basis_wage, pension, state=employment_status)
        elif employment_status==7: 
            pension = self.pension_accrual(age,0,pension,state=7)
        elif employment_status==8:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==9:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==10:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==11:
            pension = pension * self.palkkakerroin
        elif employment_status==12:
            pension = self.pension_accrual(age,0,pension,state=employment_status)
        elif employment_status==13:
            pension = self.pension_accrual(age,0,pension,state=employment_status)
        elif employment_status in {14}:
            pension = self.pension_accrual(age,basis_wage,pension,state=employment_status)
        elif employment_status==16: # ulkomailla: ei karttumaa Suomeen, karttunut eläke indeksoidaan palkkakertoimella
            pension = pension * self.palkkakerroin
        
        return pension

###################
##### Wages

    def update_wage_reduction_baseline(self,state: int,wage_reduction: float,pinkslip: bool,time_in_state: float,
            g: int,age: float,initial_reduction: bool=False, student_increase: bool=False):
        '''
        Pidetään kirjaa siitä, kuinka paljon palkkaa alennetaan työttämyyden keston suhteen,
        ja miten siitä palaudutaan
        '''
        min_reduction = self.get_min_wagereduction(g)

        if initial_reduction:
            wage_reduction=max(min_reduction,1.0-(1.0-self.wage_initial_reduction)*(1.0-wage_reduction))
        if student_increase:
            wage_reduction=max(min_reduction,wage_reduction-self.salary_const_student_final)

        if state == 16: # ulkomailla: kokoaikatyö alimpaan vanhuuseläkeikään asti, sitten vanhuuseläke
            state = 1 if age < self.min_retirementage else 2
        if state in {1,10}: # töissä
            wage_reduction=max(0,wage_reduction-self.salary_const_up)
        if state in {8,9}: # ve+töissä, reduction ei parane enää, vaan jää eläkkeellejääntihetken tasoon
            wage_reduction=max(0,wage_reduction) #-self.salary_const_up)
        elif state==12: # opiskelee
            wage_reduction=max(0,wage_reduction-self.salary_const_student)
        elif state in {0,4,13,11}: # työtön tai työelämän ulkopuolella
            wage_reduction=min(1.0,wage_reduction+self.salary_const_unemp)
        elif state in {5,6}: # äitiys-, isyys- tai vanhempainvapaa
            wage_reduction=min(1.0,wage_reduction+self.salary_const_ml)
        elif state in {3}:
            if self.update_disab_wage_reduction:
                wage_reduction=min(1.0,wage_reduction+self.salary_const_unemp)
        elif state in {7}: # kotihoidontuki tai ve tai tk
            wage_reduction=min(1.0,wage_reduction+self.salary_const_khh)
        elif state in {2}: # kotihoidontuki tai ve tai tk
            wage_reduction=min(1.0,wage_reduction+self.salary_const_retirement)
        elif state in {14}: # sairaspäiväraha
            wage_reduction=min(1.0,wage_reduction+self.salary_const_svpaiva[g])
        elif state in {15,16}: # ei muutosta (kuollut tai ulkomailla)
            wage_reduction=wage_reduction
        else: # ylivuoto, ei tiloja
            wage_reduction=wage_reduction

        return wage_reduction

    def step_wage_reduction_sigma(self,min_reduction: float,change: float,wr: float) -> float:
        '''
        Docstring for step_wage_reduction_sigma

        :param self: Description
        :param min_reduction: minimum value for reduction
        :param const: how reduction changes, if positive
        :param wr: Description
        :type wr: float
        :return: Description
        :rtype: float
        '''
        #print(f'c {change}')
        if change<0: # higher reduction
            return min(self.max_reduction_sigma,max(min_reduction,wr-change))
        else: # lower reduction
            return max(min_reduction,wr-2*change*max(0.3,wr))

    def step_wage_reduction_baseline(self,min_reduction: float,change: float,wr: float) -> float:
        '''
        Docstring for step_wage_reduction_sigma

        :param self: Description
        :param min_reduction: minimum value for reduction
        :param const: how reduction changes, if positive
        :param wr: Description
        :type wr: float
        :return: Description
        :rtype: float
        '''

        return min(0.99,max(min_reduction,wr-change))

    def get_min_wagereduction(self,g: int):
        '''
        Palkka-alennuksen alaraja (negatiivinen = palkkakorotus) sukupuolen mukaan; kalibrointiparametri.
        '''
        if g < 3:
            min_reduction=-0.04 # This is used to calibrate the modeled wages to match the observed wages
        else: # naisilla suurempi
            min_reduction=-0.04 # This is used to calibrate the modeled wages to match the observed wages

        return min_reduction

    def update_wage_reduction_sigma(self,state: int,wage_reduction: float,pinkslip: bool,time_in_state: float,
            g: int,age: float,initial_reduction: bool=False) -> float:
        '''
        Pidetään kirjaa siitä, kuinka paljon palkkaa alennetaan työttämyyden keston suhteen,
        ja miten siitä palaudutaan

        Tämä malli ei mene koskaan alle minimitason eikä yli yhden.

        Irtisanottuja työttömiä ei reduktio koske ensimmäisenä vuonna
        '''

        #print(f'emp {state} wr {wage_reduction} before')

        min_reduction = self.get_min_wagereduction(g)

        if initial_reduction:
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.wage_initial_reduction,wage_reduction) 
            
        wr_age = self.log_get_downsalaryconst(age,g)

        if state == 16: # ulkomailla: kokoaikatyö alimpaan vanhuuseläkeikään asti, sitten vanhuuseläke
            state = 1 if age < self.min_retirementage else 2
        if state in {1}: # töissä
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_up-wr_age,wage_reduction) 
        elif state in {10}: # osatöissä
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_up_osaaika-wr_age,wage_reduction) 
        elif state in {8,9}: # ve+töissä, reduction ei parane enää, vaan jää eläkkeellejääntihetken tasoon
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-wr_age,wage_reduction) 
        elif state==12: # opiskelee
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_student-wr_age,wage_reduction) 
        elif state in {11}: # työelämän ulkopuolella
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_unemp-wr_age,wage_reduction) 
        elif state in {0,4,13}: # työtön
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_unemp-wr_age,wage_reduction) 
        elif state in {5,6}: # isyys-, äitiys- tai vanhempainvapaa
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_ml-wr_age,wage_reduction) 
        elif state in {3}:
            if self.update_disab_wage_reduction:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_retirement-wr_age,wage_reduction) 
        elif state in {7}: # kotihoidontuki
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_khh-wr_age,wage_reduction) 
        elif state in {2}: # ve
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_retirement-wr_age,wage_reduction) 
        elif state in {14}: # sairaspäiväraha
            if age<50:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_svpaiva[g],wage_reduction) 
            else:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_svpaiva_over50[g],wage_reduction) 
        elif state in {15,16}: # ei muutosta (kuollut tai ulkomailla)
            wage_reduction=wage_reduction
        else: # ylivuoto, ei tiloja
            wage_reduction=wage_reduction
            print('Error in sigma reduction: state {state}')

        return wage_reduction

    def move_to_mort(self,age: float,children_under3: int,children_under7: int,children_under18: int,g: int,spouse_g: int,puoliso: bool,main_prefnoise: float,spouse_prefnoise: float):
        #time_in_state += self.timestep
        '''
        Molemmat puolisot kuolleet: nollaa tilan, asettaa tilat 15 ja palauttaa step-tuloksen (päättää episodin, jos mortstop).
        '''
        if not self.include_mort:
            print('mort not included but emp state 15')

        employment_status,spouse_empstate=15,15

        wage=0
        nextwage=0
        toe=0
        if self.mortstop:
            truncated = True
            terminated = True
        else:
            age=age+self.timestep
            terminated = bool(age >= self.max_age)
            truncated = False

        pension,raw_wage,nextwage,time_in_state=0,0,0,0
        tyoelake_maksussa=0
        pinkslip,toe,toekesto,alkanut_ansiosidonnainen=False,False,False,False
        tyoura,used_unemp_benefit,wage_reduction=0,0,0
        unemp_after_ra=0
        unempwage=0
        unempwage_basis=0
        children_under3=0
        children_under7=0
        children_under18=0
        toe58,ove_paid=False,False

        spouse_wage,spouse_pension=0,0
        spouse_wage_reduction=0
        spouse_tyoelake_maksussa=0
        puoliso_next_wage=0
        puoliso_used_unemp_benefit=0
        puoliso_unemp_benefit_left=0
        puoliso_unemp_after_ra=0
        puoliso_unempwage=0
        puoliso_unempwage_basis=0
        puoliso_toe58,puoliso_alkanut_ansiosidonnainen,puoliso_pinkslip,puoliso_ove_paid = False,False,False,False
        puoliso_toe,puoliso_toekesto=0,0
        puoliso_tyoura=0
        spouse_time_in_state=0
        kansanelake=0
        spouse_kansanelake=0
        main_wage_basis=0
        spouse_wage_basis=0
        main_paid_wage=0
        spouse_paid_wage=0
        main_life_left=0
        spouse_life_left=0
        main_until_disab=0
        spouse_until_disab=0
        time_to_marriage=0
        time_to_divorce=0
        until_child=0
        main_until_student=0
        spouse_until_student=0
        main_until_outsider=0
        spouse_until_outsider=0
        main_karenssia_jaljella=0
        spouse_karenssia_jaljella=0
        jasenyys=False
        main_humancapital,spouse_humancapital=0,0

        self.pt_actions = (0,0)
        # henkilöt tilan koodausta varten (old_wage-paikka = p.wage, ks. state_encode_persons)
        main_p = Person(is_spouse=False,empstate=employment_status,g=g,pension=pension,wage=raw_wage,tis=time_in_state,
            tyoelake_maksussa=tyoelake_maksussa,pinkslip=pinkslip,toe=toe,toekesto=toekesto,tyoura=tyoura,next_wage=nextwage,
            used_unemp_benefit=used_unemp_benefit,wage_reduction=wage_reduction,unemp_after_ra=unemp_after_ra,unempwage=unempwage,
            unempwage_basis=unempwage_basis,pvr_jaljella=0,alkanut_ansiosidonnainen=alkanut_ansiosidonnainen,toe58=toe58,ove_paid=ove_paid,
            kansanelake=kansanelake,paid_wage=main_paid_wage,basis_wage=main_wage_basis,life_left=main_life_left,
            until_disab=main_until_disab,until_student=main_until_student,until_outsider=main_until_outsider,
            karenssia_jaljella=main_karenssia_jaljella,humancapital=main_humancapital,prefnoise=main_prefnoise)
        spouse_p = Person(is_spouse=True,g=spouse_g,empstate=spouse_empstate,wage=spouse_wage,pension=spouse_pension,
            wage_reduction=spouse_wage_reduction,tyoelake_maksussa=spouse_tyoelake_maksussa,next_wage=puoliso_next_wage,
            used_unemp_benefit=puoliso_used_unemp_benefit,pvr_jaljella=puoliso_unemp_benefit_left,unemp_after_ra=puoliso_unemp_after_ra,
            unempwage=puoliso_unempwage,unempwage_basis=puoliso_unempwage_basis,alkanut_ansiosidonnainen=puoliso_alkanut_ansiosidonnainen,
            toe58=puoliso_toe58,toe=puoliso_toe,toekesto=puoliso_toekesto,tyoura=puoliso_tyoura,tis=spouse_time_in_state,
            pinkslip=puoliso_pinkslip,ove_paid=puoliso_ove_paid,kansanelake=spouse_kansanelake,paid_wage=spouse_paid_wage,
            basis_wage=spouse_wage_basis,life_left=spouse_life_left,until_disab=spouse_until_disab,until_student=spouse_until_student,
            until_outsider=spouse_until_outsider,karenssia_jaljella=spouse_karenssia_jaljella,humancapital=spouse_humancapital,
            prefnoise=spouse_prefnoise)
        self.state = self.states.state_encode_persons(main_p,spouse_p,age,children_under3,children_under7,children_under18,
                                        jasenyys,puoliso,time_to_marriage,time_to_divorce,until_child)

        if self.plotdebug:
            self.render()

        kuollut_m,kuollut_s = Person(empstate=15,g=0),Person(is_spouse=True,empstate=15,g=3)
        netto,benq,netto_omat,netto_puoliso = self.get_benefits(kuollut_m,kuollut_s,0,children_under3,children_under7,children_under18,0,
                        potential_wage=0,potential_spouse_wage=0)

        benq['omat_eq'] = 0
        benq['puoliso_eq'] = 0
        benq['eq'] = 0

        reward=0
        equivalent=0
        benq['omat_pt_act'],benq['puoliso_pt_act'] = self.pt_actions
        return np.array(self.state,dtype=np.float32), reward, terminated, truncated, self.make_step_info(benq,debug=False)

    def make_step_info(self,benq: dict,debug: bool=False) -> dict:
        '''
        Koulutuksessa palautetaan tyhjä info: koko benq (~6.5 kt) picklattaisiin
        SubprocVecEnvin prosessien välillä joka askeleella turhaan. Simuloinnissa kaikki tiedot.
        '''
        if self.train and not debug:
            return {}
        return benq

    # työsuhde: työtiloissa aina, työttömyydessä, eläkkeellä, opiskelussa, ulkopuolella ja kuolleena ei koskaan;
    # vapailla (5 äitiysvapaa, 6 isyysvapaa, 7 kotihoidontuki, 14 sairausloma) säilyy edeltävästä tilasta
    WORK_STATES = frozenset({1,8,9,10})
    NOJOB_STATES = frozenset({0,2,3,4,11,12,13,15,16})
    NO_EMIGRATION_STATES = frozenset({3,5,6}) # työkyvyttömyyseläke, äitiys- ja isyysvapaa: ei maastamuuttoa (tilasta 7 voi muuttaa)

    def update_tyosuhde(self,p: Person) -> None:
        '''
        Päivittää työsuhde-lipun tilan mukaan (vapailla 5, 6, 7 ja 14 lippu säilyy).
        '''
        if p.empstate in self.WORK_STATES:
            p.tyosuhde = True
        elif p.empstate in self.NOJOB_STATES:
            p.tyosuhde = False

    def stats_state(self,empstate: int,tyosuhde: bool=True) -> int:
        '''
        Tilastoinnin tila (0-19): äitiysvapaa ilman työsuhdetta -> 16, sairausloma ilman työsuhdetta -> 17,
        ulkomailla (ympäristön tila 16) -> 18, isyysvapaa ilman työsuhdetta -> 19.
        '''
        if empstate==16:
            return 18
        if not tyosuhde:
            if empstate==5:
                return 16
            if empstate==14:
                return 17
            if empstate==6:
                return 19
        return empstate

    def get_paid_wage(self,raw_wage: float,empstate: int,pt_act: int,old_wage: float=0,time_in_state: float=0,tyosuhde: bool=True):
        '''
        Maksettu palkka, osa-aikakerroin ja potentiaalinen palkka työmarkkinatilan ja tuntivalinnan mukaan.
        Vapailla (5, 6, 14) palkkaa maksetaan ensimmäisen jakson ajan vain työsuhteessa.
        '''
        if empstate in {14,5,6} and time_in_state<0.25 and tyosuhde:
            paid_wage = old_wage
            main_pt_factor = 0 #self.parttime_actions[empstate,pt_act]
            pot_main_wage = paid_wage
        elif empstate in {12}:
            main_pt_factor = 0 # self.parttime_actions[empstate,pt_act]
            paid_wage = 0 #main_pt_factor*raw_wage
            pot_main_wage = paid_wage
        elif empstate in {1,10,8,9}:
            main_pt_factor = self.parttime_actions[empstate,pt_act]
            paid_wage = main_pt_factor*raw_wage
            pot_main_wage = paid_wage
        else:
            main_pt_factor = 0 # self.parttime_actions[empstate,pt_act]
            paid_wage = main_pt_factor*raw_wage
            pot_main_wage = raw_wage

        return paid_wage,main_pt_factor,pot_main_wage

    def check_empwages(self,main_empstate: int,main_wage: float,spouse_empstate: int,spouse_wage: float):
        '''
        Virhetarkistus: tulostaa tilan, jos elävän ja työkykyisen henkilön palkka on lähes nolla.
        '''
        if main_empstate not in {3,15,16} and main_wage<1.0:
            print(f'main: emp {main_empstate} w {main_wage}')
            self.render()

        if spouse_empstate not in {3,15,16} and spouse_wage<1.0:
            print(f'spouse: emp {spouse_empstate} w {spouse_wage}')
            self.render()

#############################
#
# STEP
#
#############################


    def step(self, action: int, dynprog: bool=False, debug: bool=False):
        '''
        Open AI interfacen mukainen step-funktio, joka tekee askeleen eteenpäin
        toiminnon action mukaan

        Keskeinen funktio simuloinnissa
        '''
        assert self.action_space.contains(action), "%r (%s) invalid"%(action, type(action))

        m = Person(is_spouse=False) # päähenkilö
        s = Person(is_spouse=True)  # puoliso
        emp_action,emp_savaction,m.pt_action,spou_action,spou_savaction,s.pt_action = self.get_actions(action)

        if self.plotdebug and False:
            print(f'act {emp_action} s_act {spou_action}')

        # m.old_paid_wage on vanha raakapalkka URGH!
        m,s,age,children_under3,children_under7,children_under18,jasen,puoliso,\
            time_to_marriage,time_to_divorce,until_birth = self.states.state_decode_persons(self.state,m,s)
        time_to_abroad,spouse_time_to_abroad = self.states.decode_time_to_abroad(self.state)
        m.hist,s.hist = self.infostate.histories()

        m.wage = m.next_wage
        s.wage = s.next_wage
        m.old_empstate = m.empstate
        s.old_empstate = s.empstate

        self.check_empwages(m.empstate,m.wage,s.empstate,s.wage)
        m.paid_wage,m.pt_factor,pot_main_wage = self.get_paid_wage(m.wage,m.empstate,m.pt_action,m.old_paid_wage,m.tis,tyosuhde=m.tyosuhde)
        s.paid_wage,s.pt_factor,pot_spou_wage = self.get_paid_wage(s.wage,s.empstate,s.pt_action,s.old_paid_wage,s.tis,tyosuhde=s.tyosuhde)

        #print(f'm.old_wage {m.old_wage} m.old_paid_wage {m.old_paid_wage} main paid wage {m.paid_wage} ')
        #print(f's.old_wage {s.old_wage} s.old_paid_wage {s.old_paid_wage} spou paid wage {s.paid_wage} ')

        intage=int(math.floor(age))
        t=round((age-self.min_age)/self.timestep)
        m.moved=False
        s.moved=False

        emigrated,returned = 0,0
        time_to_abroad_next,spouse_time_to_abroad_next = time_to_abroad,spouse_time_to_abroad
        if self.randomness: # can be disabled for testing purposes
            # kaikki satunnaisuus kerralla
            sattuma = self.np_random.uniform(size=9)
            sattuma2 = self.np_random.uniform(size=9)

            # muuttoliike: avo- tai aviopari muuttaa yhdessä, sinkut (myös leski) kukin erikseen. Maastamuuttanut on
            # tilassa 16, säilyttää vain työeläkkeen. Kantaväestö (ei maahanmuuttajat) voi palata. Muuttoaskeleella
            # muut siirtymät ohitetaan. Muuton ajankohta on arvottu etukäteen (time_to_abroad ja spouse_time_to_abroad
            # tilassa, ks. draw_time_to_abroad): Suomessa aika maastamuuttoon, ulkomailla aika paluuseen. Muutto
            # tapahtuu askeleella, jolla aikaa on jäljellä 0. Parilla on yhteinen ajastin, joka arvotaan päähenkilön
            # taustan mukaan; sinkun ajastin oman taustan mukaan. Parit ovat aina samassa maassa: jos eri maissa asuvat
            # sinkut pariutuvat, ulkomailla oleva palaa Suomeen (ks. avioituminen).
            # FIXME: jos seka-parin päähenkilö kuolee, leski jatkaa parin (päähenkilön taustan mukaan arvotulla) ajastimella
            if self.include_emigration:
                if puoliso and m.empstate!=15 and s.empstate!=15:
                    time_to_abroad_next,emigrated,returned = self.migrate((m,s),age,time_to_abroad,m.ulkomaalaistausta,True)
                    spouse_time_to_abroad_next = time_to_abroad_next
                else:
                    cap = self.states.time_to_abroad_cap
                    e_m = r_m = e_s = r_s = 0
                    if m.empstate!=15:
                        time_to_abroad_next,e_m,r_m = self.migrate((m,),age,time_to_abroad,m.ulkomaalaistausta,False)
                    else:
                        time_to_abroad_next = cap
                    if s.empstate!=15:
                        spouse_time_to_abroad_next,e_s,r_s = self.migrate((s,),age,spouse_time_to_abroad,s.ulkomaalaistausta,False)
                    else:
                        spouse_time_to_abroad_next = cap
                    emigrated,returned = e_m+e_s,r_m+r_s

            if self.include_spouses:
                #puoliso = self.update_family(puoliso,age,m.empstate,s.empstate,sattuma)
                if m.empstate not in {15} and s.empstate not in {15}:
                    if puoliso:
                        if time_to_divorce <= 0:
                            puoliso = False
                            time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,m.g,s.g,m.prefnoise)
                            # erossa puoliso saa oman muuttoajastimen; päähenkilö jatkaa parin ajastimella
                            if self.include_emigration:
                                spouse_time_to_abroad_next = self.draw_time_to_abroad(age+self.timestep,s.empstate==16,s.ulkomaalaistausta)
                        else:
                            time_to_divorce -= self.timestep
                    else:
                        if time_to_marriage <= 0:
                            puoliso = True
                            time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,m.g,s.g,m.prefnoise)
                            if (m.empstate==16) != (s.empstate==16):
                                # toinen ulkomailla, toinen Suomessa: ulkomailla oleva palaa Suomeen ja pari asuu Suomessa.
                                # Jos päähenkilö palaa, parille arvotaan uusi maastamuuton ajankohta päähenkilön taustan mukaan;
                                # muuten pari jatkaa Suomessa olleen päähenkilön ajastimella.
                                if m.empstate==16:
                                    self.move_from_abroad(m, age, True)
                                    if self.include_emigration:
                                        time_to_abroad_next = self.draw_time_to_abroad(age+self.timestep,False,m.ulkomaalaistausta)
                                else:
                                    self.move_from_abroad(s, age, True)
                                returned += 1
                            # parilla yhteinen muuttoajastin (päähenkilön)
                            spouse_time_to_abroad_next = time_to_abroad_next
                        else:
                            time_to_marriage -= self.timestep
            else:
                puoliso=False

            if until_birth <= 0.0: # vanhempainvapaa
                # ikä valittu äidin iän mukaan. oikeastaan tämä ei mene ihan oikein miehille
                if s.empstate not in {3,15,16}: # äiti ei ole tiloissa 3, 15 tai 16 (ulkomailla)
                    until_birth = self.comp_until_birth(s.g,age,children_under18,initial=False)
                    self.infostate.add_child(age)
                    self.move_to_motherleave(s, age)
                    s.wage_reduction = self.update_wage_reduction(s.empstate,s.wage_reduction,s.pinkslip,s.tis,s.g,age)
                    s.moved = True
                    if sattuma[4]<0.90 and m.empstate not in {3,15,16}:
                        self.move_to_fatherleave(m, age)
                        m.wage_reduction = self.update_wage_reduction(m.empstate,m.wage_reduction,m.pinkslip,m.tis,m.g,age)
                        m.moved = True
            # siirtymät
            if m.empstate!=15 and not m.moved:
                if m.life_left <= 0 and self.include_mort:
                    if puoliso: # avo- tai avioliitossa
                        # huomioi vain maksussa olevan puolison eläkkeen. Ei taida olla oikein.
                        s.tyoelake_maksussa = self.comp_familypension(puoliso,m.empstate,s.empstate,
                            m.tyoelake_maksussa,m.pension,age,s.tyoelake_maksussa,
                            s.pension,children_under18,False)
                    puoliso = self.move_to_deceiced(m)
                    m.moved = True
                elif m.until_disab <= 0 and m.empstate not in {3,14,15,16}:
                    emp_action=11 # disability
                elif m.until_student <= 0.0 and m.empstate in {0,1,4,10,11,13} and age<self.min_retirementage and not m.moved: # opiskelu sisään, myös työvoiman ulkopuolelta; not in {2,3,5,6,7,8,9,12,14,15,16}
                    self.move_to_student(m, age, puoliso)
                    m.wage_reduction = self.update_wage_reduction(m.empstate,m.wage_reduction,m.pinkslip,m.tis,m.g,age)
                    m.moved = True
                elif m.until_outsider <= 0.0 and m.empstate in {0,1,4,10,12,13} and age<self.max_retirementage and not m.moved: # not in {2,3,5,6,7,8,9,11,15}, outsider sisään
                    self.move_to_outsider(m, age, puoliso)
                    m.wage_reduction = self.update_wage_reduction(m.empstate,m.wage_reduction,m.pinkslip,m.tis,m.g,age)
                    m.moved = True

            if s.empstate!=15 and not s.moved:
                if s.life_left <= 0 and s.empstate!=15 and self.include_mort:
                    if puoliso: # avo- tai avioliitossa
                        # huomioi vain maksussa olevan puolison eläkkeen. Ei taida olla oikein.
                        m.tyoelake_maksussa = self.comp_familypension(puoliso,s.empstate,m.empstate,
                            s.tyoelake_maksussa,s.pension,age,m.tyoelake_maksussa,
                            m.pension,children_under18,True)
                    puoliso = self.move_to_deceiced(s)
                    s.moved = True
                elif s.until_disab <= 0 and s.empstate not in {3,14,15,16}:
                    spou_action=11 # disability
                elif s.until_student <= 0.0 and s.empstate in {0,1,4,10,11,13} and age<self.min_retirementage and not s.moved: # opiskelu sisään, myös työvoiman ulkopuolelta; not in {2,3,5,6,7,8,9,12,14,15,16}
                    self.move_to_student(s, age, puoliso)
                    s.wage_reduction = self.update_wage_reduction(s.empstate,s.wage_reduction,s.pinkslip,s.tis,s.g,age)
                    s.moved = True
                elif s.until_outsider <= 0.0 and s.empstate in {0,1,4,10,12,13} and age<self.max_retirementage and not s.moved: # outsider sisään, not in {2,3,5,6,7,8,9,11,12,15}:
                    self.move_to_outsider(s, age, puoliso)
                    s.wage_reduction = self.update_wage_reduction(s.empstate,s.wage_reduction,s.pinkslip,s.tis,s.g,age)
                    s.moved = True
        else:
            # tn ei ole koskaan alle rajan, jos tämä on 1
            sattuma = np.ones(9)
            sattuma2 = np.ones(9)

        if m.empstate==15 and s.empstate==15: # both deceiced
            return self.move_to_mort(age,children_under3,children_under7,children_under18,m.g,s.g,puoliso,m.prefnoise,s.prefnoise)

        #karenssia_jaljella,s.karenssia_jaljella=0,0 # karenssi max 3m
        if age >= self.max_retirementage and m.empstate not in {2,3,15,16}:
            if sattuma[2]<0.8:
                self.move_to_retirement(m, age, m.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=bool(puoliso))
                m.pinkslip = False
                m.wage_reduction = self.update_wage_reduction(m.empstate,m.wage_reduction,m.pinkslip,m.tis,m.g,age)
                m.karenssia_jaljella=0
                m.moved = True

        if age >= self.max_retirementage and s.empstate not in {2,3,15,16}:
            if sattuma2[2]<0.8:
                self.move_to_retirement(s, age, s.unemp_after_ra, all_acc=True, scale_acc=True, has_spouse=bool(puoliso))
                s.pinkslip = False
                s.wage_reduction = self.update_wage_reduction(s.empstate,s.wage_reduction,s.pinkslip,s.tis,s.g,age)
                s.karenssia_jaljella=0
                s.moved = True

        if (not m.moved) and m.empstate != 15:
            # hoidetaan tilasiirtymät ja -pysymiset alirutiineilla, joita kutsutaan mäppäämällä tila funktioksi,
            # jota sitten kutsutaan
            self.map_stays[m.empstate](m,emp_action,age,sattuma,intage,children_under3,children_under18,puoliso)
            m.wage_reduction = self.update_wage_reduction(m.empstate,m.wage_reduction,m.pinkslip,m.tis,m.g,age)

        if (not s.moved) and s.empstate != 15:
            # hoidetaan tilasiirtymät ja -pysymiset alirutiineilla, joita kutsutaan mäppäämällä tila funktioksi,
            # jota sitten kutsutaan
            self.map_stays[s.empstate](s,spou_action,age,sattuma2,intage,children_under3,children_under18,puoliso)
            s.wage_reduction = self.update_wage_reduction(s.empstate,s.wage_reduction,s.pinkslip,s.tis,s.g,age)

        # työsuhde siirtymien jälkeen
        self.update_tyosuhde(m)
        self.update_tyosuhde(s)

        m.paid_wage,m.pt_factor,pot_main_wage = self.get_paid_wage(m.wage,m.empstate,m.pt_action,m.old_paid_wage,m.tis-0.25,tyosuhde=m.tyosuhde)
        s.paid_wage,s.pt_factor,pot_spou_wage = self.get_paid_wage(s.wage,s.empstate,s.pt_action,s.old_paid_wage,s.tis-0.25,tyosuhde=s.tyosuhde)

        m.pension = self.update_pension_accrual(m.pension,age,m.paid_wage,m.old_paid_wage,m.empstate,m.unempwage_basis,m.ove_paid,m.basis_wage)
        s.pension = self.update_pension_accrual(s.pension,age,s.paid_wage,s.old_paid_wage,s.empstate,s.unempwage_basis,s.ove_paid,s.basis_wage)

        netto,benq,netto_main,netto_spou = self.get_benefits(m,s,age,children_under3,children_under7,children_under18,puoliso,
                    potential_wage=pot_main_wage,potential_spouse_wage=pot_spou_wage,kassanjasen=jasen)

        # after this, we prepare for the next step
        old_age = age # utility computation
        age = age + self.timestep
        terminated = bool(age >= self.max_age)
        truncated = False
        done = terminated or truncated

        # Opiskelusta poistuneelle arvotaan aika opiskelijaksi siirtymiseen (sisäänvirtaintensiteetti) kaikilla
        # poistumisreiteillä (työvoiman ulkopuolelle, sairaus, vanhempainvapaa, tk, ulkomaille). Muuten opiskelun
        # ajastin jää opiskelusta poistumisen ajastimeksi ja palauttaa opiskelijaksi pian (ks. stay_student).
        for p in (m,s):
            if p.old_empstate == 12 and p.empstate not in {12,15}:
                p.until_student = self.comp_time_to_study(0,old_age,p.g)

        # UPDATE parameters
        until_birth,m.life_left,s.life_left,m.until_disab,s.until_disab,m.until_student,s.until_student,m.until_outsider,s.until_outsider = \
            self.update_times(age,m.empstate,s.empstate,until_birth,m.life_left,s.life_left,m.until_disab,s.until_disab,
                m.until_student,s.until_student,m.until_outsider,s.until_outsider)

        # UPDATE työssäoloehto (toe)
        m.used_unemp_benefit,m.alkanut_ansiosidonnainen,m.unempwage_basis,m.pvr_jaljella,\
         m.toe,m.toekesto,m.toe58,m.unempwage,children_under3,children_under7,children_under18,jasen = \
            self.update_toes(t,age,m.tyoura,m.empstate,m.paid_wage,m.basis_wage,m.unempwage_basis,m.hist,
                    m.used_unemp_benefit,m.alkanut_ansiosidonnainen,m.unempwage)

        s.used_unemp_benefit,s.alkanut_ansiosidonnainen,s.unempwage_basis,s.pvr_jaljella,\
         s.toe,s.toekesto,s.toe58,s.unempwage,_,_,_,jasen = \
            self.update_toes(t,age,s.tyoura,s.empstate,s.paid_wage,s.basis_wage,s.unempwage_basis,s.hist,
                    s.used_unemp_benefit,s.alkanut_ansiosidonnainen,s.unempwage)

        # compute utilities
        # ulkomailla: hyöty kuten Suomessa kokoaikatyössä (alle alimman vanhuuseläkeiän) tai vanhuuseläkkeellä
        # (ks. abroad_utility_inputs); tulot eivät sisälly Suomen summiin
        u_main_state,u_main_pt,netto_main = self.abroad_utility_inputs(m,old_age,netto_main,benq,'omat_')
        u_spou_state,u_spou_pt,netto_spou = self.abroad_utility_inputs(s,old_age,netto_spou,benq,'puoliso_')
        if not done:
            reward_main,main_equivalent = self.log_utility(netto_main,u_main_state,old_age,g=m.g,pinkslip=m.pinkslip,prefnoise=m.prefnoise,pt_factor=u_main_pt,
                                                           children_under_3y=children_under3,children_under_7y=children_under7,spouse=puoliso,spouse_empstate=u_spou_state)
            reward_spou,spou_equivalent = self.log_utility(netto_spou,u_spou_state,old_age,g=s.g,pinkslip=s.pinkslip,prefnoise=s.prefnoise,pt_factor=u_spou_pt,
                                                           children_under_3y=children_under3,children_under_7y=children_under7,spouse=puoliso,spouse_empstate=u_main_state)
            reward=reward_main+reward_spou
            equivalent=main_equivalent+spou_equivalent
            
            if not np.isfinite(reward_main):
                print('omat',netto_main,reward_main)
            if not np.isfinite(reward_spou):
                print('puoliso',netto_spou,reward_spou)

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent
            benq['omat_dis_wage5y'] = self.main_dis_wage5y
            benq['puoliso_dis_wage5y'] = self.spouse_dis_wage5y
            benq['eq'] = equivalent
        elif self.steps_beyond_done is None:
            self.steps_beyond_done = 0

            m.tyoelake_maksussa += self.elinaikakerroin*m.pension # ei ihan oikein! lykkäyskorotus puuttuu, optimoijan pitäisi huomata, joten ei vaikutusta?
            m.pension=0.0
            s.tyoelake_maksussa += self.elinaikakerroin*s.pension # ei ihan oikein! lykkäyskorotus puuttuu, optimoijan pitäisi huomata, joten ei vaikutusta?
            s.pension=0.0

            netto,benq,netto_main,netto_spou = self.get_benefits(m,s,age,children_under3,children_under7,children_under18,puoliso,
                potential_wage=pot_main_wage,potential_spouse_wage=pot_spou_wage)
            u_main_state,_,netto_main = self.abroad_utility_inputs(m,old_age,netto_main,benq,'omat_')
            u_spou_state,_,netto_spou = self.abroad_utility_inputs(s,old_age,netto_spou,benq,'puoliso_')

            if u_main_state in {2,3,8,9}: # retired (myös ulkomailla vanhuuseläkkeellä)
                reward_main,main_equivalent = self.log_utility(netto_main,u_main_state,old_age,g=m.g,pinkslip=m.pinkslip,prefnoise=m.prefnoise,
                                                               children_under_3y=children_under3,spouse=puoliso,spouse_empstate=u_spou_state)
                reward_main,k = self.terminal_pension_utility(reward_main,m.life_left) # gamma-diskonttaus, eläkeindeksi log-hyötyyn
                npv0 = k
                npv = self.npv_pension[k]
            else:
                # giving up the pension
                reward_main,main_equivalent = 0.0,0.0
                npv,npv0 = 0.0,0.0

            if u_spou_state in {2,3,8,9}: # retired (myös ulkomailla vanhuuseläkkeellä)
                reward_spou,spou_equivalent = self.log_utility(netto_spou,u_spou_state,old_age,g=s.g,pinkslip=s.pinkslip,prefnoise=s.prefnoise,
                                                               children_under_3y=children_under3,spouse=puoliso,spouse_empstate=u_main_state)
                reward_spou,k = self.terminal_pension_utility(reward_spou,s.life_left) # gamma-diskonttaus, eläkeindeksi log-hyötyyn
                p_npv0 = k
                p_npv = self.npv_pension[k]
            else:
                # giving up the pension
                reward_spou,spou_equivalent = 0.0,0.0
                p_npv,p_npv0=0.0,0.0

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent

            # updates benq directly
            self.scale_q(npv,npv0,p_npv,p_npv0,benq,age)

            # total reward is
            reward=reward_main+reward_spou
            equivalent=main_equivalent+spou_equivalent
            benq['eq'] = equivalent
            benq['omat_dis_wage5y'] = self.main_dis_wage5y
            benq['puoliso_dis_wage5y'] = self.spouse_dis_wage5y
            m.pinkslip = False
        else:
            if self.steps_beyond_done == 0:
                logger.warn("You are calling 'step()' even though this environment has already returned done = True. You should always call 'reset()' once you receive 'done = True' -- any further steps are undefined behavior.")
            self.steps_beyond_done += 1
            reward = 0.0
            equivalent = 0.0
            main_equivalent = 0.0
            spou_equivalent = 0.0

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent
            benq['omat_dis_wage5y'] = 0
            benq['puoliso_dis_wage5y'] = 0
            benq['eq'] = equivalent

        # työllisyyspreferenssin AR(1)-päivitys palkkion jälkeen, kerran neljänneksessä
        if m.empstate != 15:
            m.prefnoise = self.update_prefnoise(m.prefnoise,m.g)
        if s.empstate != 15:
            s.prefnoise = self.update_prefnoise(s.prefnoise,s.g)

        # seuraava palkka tiedoksi valuaatioapproksimaattorille
        if m.empstate in {15}:
            m.next_wage=0
        else:
            m.next_wage = self.get_wage(age,m.wage_reduction)

        if s.empstate in {15}:
            s.next_wage=0
        else:
            s.next_wage = self.get_spousewage(age,s.wage_reduction)

        # Suomessa asumisaika kasvaa, kun henkilö on elossa eikä ulkomailla
        for p in (m,s):
            if p.empstate not in {15,16}:
                p.asumisaika += self.timestep

        self.pt_actions = (m.pt_action,s.pt_action)
        self.state = self.states.state_encode_persons(m,s,age,children_under3,children_under7,children_under18,
                                jasen,puoliso,time_to_marriage,time_to_divorce,until_birth,time_to_abroad=time_to_abroad_next,
                                spouse_time_to_abroad=spouse_time_to_abroad_next)

        #self.check_cstate()
        if self.plotdebug:
            self.render(done=done,reward=reward,netto=netto,benq=benq,netto_omat=netto_main,netto_puoliso=netto_spou)

        # muuttoliike tilastoille (ks. add_v12)
        benq['emigrated'] = emigrated
        benq['returned'] = returned
        benq['immigrant'] = int(m.ulkomaalaistausta or s.ulkomaalaistausta)
        benq['omat_ulkomaalaistausta'] = int(m.ulkomaalaistausta)
        benq['puoliso_ulkomaalaistausta'] = int(s.ulkomaalaistausta)

        rew = np.float32(reward)

        # tuntivalinta ei ole tilassa, joten tilastot lukevat sen infosta
        benq['omat_pt_act'],benq['puoliso_pt_act'] = self.pt_actions
        return np.array(self.state,dtype=np.float32), reward, terminated, truncated, self.make_step_info(benq,debug=debug)

    def update_toes(self,t: float,age: float,tyoura: float,empstate: int,main_paid_wage: float,main_basis_wage: float,unempwage_basis: float,hist: PersonHistory,
                    used_unemp_benefit: float,alkanut_ansiosidonnainen: bool,unempwage_old: float):
        '''
        Päivittää henkilön historian ja laskee työssäoloehdon, 500 päivän oikeuden, kassanjäsenyyden,
        ansiopäivärahan perustepalkan ja jäljellä olevat päivärahapäivät askeleen lopussa.
        '''
        toe58 = self.infostate.check_toe58(hist,age,tyoura)
        work={1,10}
        retired={2,8,9}
        self.infostate.kassanjasenyys_update(age,empstate,self.np_random)
        self.infostate.update(hist,t,empstate,main_paid_wage,main_basis_wage,unempwage_basis)

        toe,toekesto,unempwage,children_under3,children_under7,children_under18 = self.comp_infostats(hist,age)
        if age >= 58 and self.suojasaanto_toe58: # suojasääntö
            unempwage = max(unempwage,unempwage_old)

        if empstate in work and self.tyossaoloehto(toe,tyoura,age):
            used_unemp_benefit=0
            alkanut_ansiosidonnainen=False
            #if alkanut_ansiosidonnainen>0:
            #    if not self.infostate_check_aareset(age):
            #        alkanut_ansiosidonnainen=0
        elif empstate in retired:
            alkanut_ansiosidonnainen=False
        #if (not alkanut_ansiosidonnainen) or age>self.max_unemploymentbenefitage:
        #    unempwage_basis=0

        if empstate not in {2,3,8,9,15} and age<self.max_unemploymentbenefitage:
            if self.porrasta_toe and (empstate in {0,4} or alkanut_ansiosidonnainen):
                old_toe = self.infostate.comp_oldtoe(hist)
                pvr_jaljella = self.comp_unempdays_left(used_unemp_benefit,tyoura,age,toe,empstate,alkanut_ansiosidonnainen,toe58,old_toe,printti=False)
            else:
                pvr_jaljella = self.comp_unempdays_left(used_unemp_benefit,tyoura,age,toe,empstate,alkanut_ansiosidonnainen,toe58,toekesto)
        else:
            pvr_jaljella=0

        jasen = self.get_kassanjasenyys()

        return used_unemp_benefit,alkanut_ansiosidonnainen,unempwage_basis,pvr_jaljella,toe,toekesto,toe58,unempwage,\
               children_under3,children_under7,children_under18,jasen

    def update_times(self,age,main_empstate,spouse_empstate,until_birth,main_life_left,spouse_life_left,main_until_disab,spouse_until_disab,
                     main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider):

        '''
        Kuluttaa ajastimia yhden askeleen verran (syntymä, kuolema, sairastuminen, opiskelu, työvoiman ulkopuolelle siirtyminen).
        '''
        if age<=55 and spouse_empstate not in {3,15,16}:
            until_birth -= self.timestep

        if main_empstate != 15:
            main_life_left -= self.timestep

        if spouse_empstate != 15:
            spouse_life_left -= self.timestep

        if main_empstate not in {3,14,15,16}:
            main_until_disab -= self.timestep
            main_until_student -= self.timestep
            main_until_outsider -= self.timestep

        if spouse_empstate not in {3,14,15,16}:
            spouse_until_disab -= self.timestep
            spouse_until_student -= self.timestep
            spouse_until_outsider -= self.timestep

        return until_birth,main_life_left,spouse_life_left,main_until_disab,spouse_until_disab,main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider

    def scale_q(self,npv: float,npv0: float,p_npv: float,p_npv0: float,benq: dict,age: float) -> None:
        '''
        Scaling the incomes etc by a discounted nominal present value
        '''
        omat='omat_'
        puoliso='puoliso_'

        v_pens={omat: npv, puoliso: p_npv}
        v0_pens={omat: npv0, puoliso: p_npv0}
        for alku in {omat,puoliso}:
            p1=v_pens[alku]
            p2=v0_pens[alku]
            benq[alku+'verot'] *= p1
            benq[alku+'etuustulo_brutto'] *= p1
            benq[alku+'ylevero'] *= p1
            benq[alku+'alv'] *= p1
            benq[alku+'valtionvero'] *= p1
            benq[alku+'kunnallisvero'] *= p1
            benq[alku+'asumistuki'] *= p1   # eläkeläisen asumistuki puuttuu??
            benq[alku+'tyotvakmaksu'] *= p1 # tätä ei oikeastaan tarvita, mutta ei haittaa
            benq[alku+'sairausvakuutusmaksu'] *= p1 # sairaanhoitomaksu maksetaan myös eläketulosta
            benq[alku+'elake_maksussa'] *= p1
            benq[alku+'tyoelake'] *= p1 
            #benq[alku+'tyokyvyttomyyselake'] *= p1
            #benq[alku+'osittainenvanhuuselake'] *= p1
            benq[alku+'vanhuuselake'] *= p1
            benq[alku+'kansanelake'] *= p1 # p.o. kelaindeksillä
            benq[alku+'takuuelake'] *= p1 # p.o. kelaindeksillä
            benq[alku+'kokoelake'] *= p1
            benq[alku+'perustulo'] *= p1
            benq[alku+'toimeentulotuki'] *= p1
            benq[alku+'netto'] *= p1
            benq[alku+'etuustulo_netto'] *= p1
            benq[alku+'eq'] *= p1
            benq[alku+'multiplier'] = p2

        benq['verot'] = benq[omat+'verot']+benq[puoliso+'verot']
        benq['etuustulo_brutto'] = benq[omat+'etuustulo_brutto']+benq[puoliso+'etuustulo_brutto']
        benq['ylevero'] = benq[omat+'ylevero']+benq[puoliso+'ylevero']
        benq['alv'] = benq[omat+'alv']+benq[puoliso+'alv']
        benq['valtionvero'] = benq[omat+'valtionvero']+benq[puoliso+'valtionvero']
        benq['kunnallisvero'] = benq[omat+'kunnallisvero']+benq[puoliso+'kunnallisvero']
        benq['asumistuki'] = benq[omat+'asumistuki']+benq[puoliso+'asumistuki']
        benq['tyotvakmaksu'] = benq[omat+'tyotvakmaksu']+benq[puoliso+'tyotvakmaksu']
        benq['sairausvakuutusmaksu'] = benq[omat+'sairausvakuutusmaksu']+benq[puoliso+'sairausvakuutusmaksu']
        benq['elake_maksussa'] = benq[omat+'elake_maksussa']+benq[puoliso+'elake_maksussa']
        benq['tyoelake'] = benq[omat+'tyoelake']+benq[puoliso+'tyoelake']
        benq['tyokyvyttomyyselake'] = benq[omat+'tyokyvyttomyyselake']+benq[puoliso+'tyokyvyttomyyselake']
        benq['osittainenvanhuuselake'] = benq[omat+'osittainenvanhuuselake']+benq[puoliso+'osittainenvanhuuselake']
        benq['vanhuuselake'] = benq[omat+'vanhuuselake']+benq[puoliso+'vanhuuselake']
        benq['kansanelake'] = benq[omat+'kansanelake']+benq[puoliso+'kansanelake']
        benq['takuuelake'] = benq[omat+'takuuelake']+benq[puoliso+'takuuelake']
        benq['kokoelake'] = benq[omat+'kokoelake']+benq[puoliso+'kokoelake']
        #delta = benq['kokoelake'] - benq['kansanelake'] - benq['takuuelake'] - benq['tyoelake']
        benq['perustulo'] = benq[omat+'perustulo']+benq[puoliso+'perustulo']
        benq['toimeentulotuki'] = benq[omat+'toimeentulotuki']+benq[puoliso+'toimeentulotuki']
        benq['netto'] = benq[omat+'netto']+benq[puoliso+'netto']
        benq['etuustulo_netto'] = benq[omat+'etuustulo_netto']+benq[puoliso+'etuustulo_netto']
        benq['eq'] = benq[omat+'eq']+benq[puoliso+'eq']
        #benq['multiplier'] = (benq[omat+'multiplier']+benq[puoliso+'multiplier'])/2

    ##################
    ###
    ###     UTILITY
    ###
    ##################

    def log_utility_params(self):
        #
        # OVE - YES
        # MORT - YES
        # DETERMINISTIC
        #

        # scaling for economic cycle reduction for penalty terms (1.0 = no reduction)
        # 2018 sopiva
        #self.workfactor_m = 0.95
        #self.workfactor_w = 0.91

        # 2024 sopiva
        '''
        Hyötyfunktion parametrit: työn haitat (kappa) sukupuolittain, palkka-alennusten nopeudet ja tilojen kappa-termit.
        '''
        self.workfactor_m = 1.25 # 45
        self.workfactor_w = 1.15 # 23

        self.max_reduction_sigma = 0.60

        # heikentymiset
        self.salary_const_unemp = 0.015*self.timestep # työttömyydestä palkka alenee tämän verran vuodessa
        self.salary_const_khh = 0.0025*self.timestep # 0.015 # työttämyydestä palkka alenee tämän verran vuodessa, taso huomioitu jo keskipalkoissa (yksilökohtaisuus jää tänne); palkkapenalty on jo mukana keskipalkoissa, joten tässä ei
        self.salary_const_ml = 0.000*self.timestep # vanhempainvapaasta palkka alenee tämän verran vuodessa; palkkapenalty on jo mukana keskipalkoissa, joten tässä ei
        self.salary_const_retirement = 0.10*self.timestep # vanhuuseläkkeellä muutos nopeampaa
        self.salary_const_svpaiva_over50 = np.array([0.30,0.25,0.20,0.30,0.25,0.20])*self.timestep # pitkällä svpäivärahalla muutos nopeaa fyysisissä töissä
        self.salary_const_svpaiva = np.array([0.225,0.225,0.20,0.225,0.225,0.20])*self.timestep # pitkällä svpäivärahalla muutos nopeaa fyysisissä töissä
        self.salary_const_down_men_30 = 0.0000*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_40 = 0.0025*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_50 = 0.0050*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_60 = 0.0100*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_30 = 0.000*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_40 = 0.0025*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_50 = 0.0050*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_60 = 0.0100*self.timestep # iän mukana osaaminen heikkenee

        # korotukset
        self.salary_const_up = 0.0275*self.timestep # työssäolo palauttaa ansioita tämän verran vuodessa
        self.salary_const_up_osaaika = 0.0200*self.timestep # osa-aikainen työssäolo palauttaa ansioita tämän verran vuodessa
        self.salary_const_student = 0.0250*self.timestep # opiskelu pienentää leikkausta tämän verran vuodessa
        self.salary_const_student_final = 0.05 # opiskelu pienentää leikkausta tämän verran vuodessa

        # mu lähellä vanhuuseläkeikää
        self.max_mu_age  =  self.min_retirementage+15.0 # tätä pidempää ei lisäpenaltyä

        # miesten utiliteetti-parametrit
        if True:
            self.men_mu_scale_kokoaika_before = 0.050 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_scale_kokoaika_after = 0.080 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_age  =  self.min_retirementage - 3.0
        else:
            self.men_mu_scale_kokoaika_before = self.workfactor_m * 0.040 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_scale_kokoaika_after = self.workfactor_m * 0.025 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_age  =  self.min_retirementage - 10.0

        self.men_kappa_hoitovapaa = 0.030 # hyöty henkilölle hoitovapaalla olosta
        self.men_kappa_under_3y = 0.010
        self.men_kappa_under_3y_single = 0.0840
        self.men_kappa_under_7y = 0.000
        self.men_kappa_under_7y_single = 0.0500
        self.men_kappa_ve = 0.0
        self.men_kappa_ve_spouse = 0.200
        self.men_kappa_pinkslip_young = -0.100
        self.men_kappa_pinkslip_young_tmtuki = -0.200 # kuvaa sitä, että toimeentulotuessa huomioidaan varat (joita ei ole mallissa)
        self.men_kappa_pinkslip_middle = -0.150
        self.men_kappa_pinkslip_elderly = -0.075
        self.men_kappa_pinkslip_putki = -0.300 # penalty siitä että jää suoraan työttömyydestä eläkkeelle
        self.men_kappa_param =  self.workfactor_m * np.array([-0.220, -0.300, -0.400, -0.570, -0.700, -0.850 ]) # np.array([-0.410, -0.450, -0.470, -0.500, -0.590, -1.650 ]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h
        self.men_kappa_breadwinner = 0.90 * self.men_kappa_param
        self.men_student_kappa_param = np.array([0.0, 0.0, 0.0, -100.0, -100.0, -100.0]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h

        # naisten utiliteetti-parametrit
        if True:
            self.women_mu_scale_kokoaika_before = 0.050 # how much penalty is associated with work increase with age after mu_age
            self.women_mu_scale_kokoaika_after = 0.100  # how much penalty is associated with work increase with age after mu_age
            self.women_mu_age  =  self.min_retirementage - 3.0 
        else:
            self.women_mu_scale_kokoaika_before = self.workfactor_w * 0.045 # how much penalty is associated with work increase with age after mu_age
            self.women_mu_scale_kokoaika_after = self.workfactor_w * 0.030  # how much penalty is associated with work increase with age after mu_age
            self.women_mu_age  =  self.min_retirementage - 10.0 

        self.women_kappa_hoitovapaa = 0.100
        self.women_kappa_under_3y = 0.060
        self.women_kappa_under_3y_single = 0.250
        self.women_kappa_under_7y = 0.020
        self.women_kappa_under_7y_single = 0.100
        self.women_kappa_ve = 0.0
        self.women_kappa_ve_spouse = 0.2
        self.women_kappa_pinkslip_young = -0.100
        self.women_kappa_pinkslip_young_tmtuki = -0.250 # kuvaa sitä, että toimeentulotuessa huomioidaan varat (joita ei ole mallissa)
        self.women_kappa_pinkslip_middle = -0.090
        self.women_kappa_pinkslip_elderly = -0.050
        self.women_kappa_pinkslip_putki = -0.130 # penalty siitä että jää suoraan työttömyydestä eläkkeelle
        self.women_kappa_param = self.workfactor_w * np.array([-0.180, -0.260, -0.400, -0.570, -0.700, -0.870]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h
        self.women_kappa_breadwinner = 0.95 * self.women_kappa_param
        self.women_student_kappa_param = np.array([0.0, 0.0, 0.0, -100.0, -100.0, -100.0]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h

        self.both_kappa_hoitovapaa = -1.0 # penalty, joka estää molempia menemästä hoitovapaalle yhtävaikaa

        # miesten ja naisten utiliteetti-parametrit
        self.kappa_student = 0.0
        self.kappa_svpaivaraha = -0.5

    def map_pt_kappa(self,pt_factor,nu,div):
        '''
        Työn haitta logaritmisesta vapaa-ajan hyödystä (nu = paino, div = maksimityöaika).
        '''
        return (1-nu)/nu*math.log(1-pt_factor/div)

    def map_pt_kappa_v2(self,pt_factor,g):
        '''
        Työn haitta taulukosta työajan (8 h välein) ja sukupuolen mukaan.
        '''
        n=round(pt_factor*4.0)-1
        #print(n,pt_factor,'v2')
        if g<3:
            return self.men_kappa_param[n]
        else:
            return self.women_kappa_param[n]

    def map_pt_kappa_v3(self,pt_factor,g,prefnoise,married: int):
        '''
        Returns the kappa parameter based on the given inputs.'''
        map_of_reduction=np.array([8/40,16/40,24/40,32/40,40/40,48/40])
        n = (np.abs(map_of_reduction - pt_factor)).argmin()
        #print('v3',self.men_kappa_breadwinner[n]+prefnoise*pt_factor,self.men_kappa_breadwinner[n]+pt_factor)
        if g<3:
            if married:
                return self.men_kappa_breadwinner[n]+prefnoise*pt_factor
            else:
                return self.men_kappa_param[n]+prefnoise*pt_factor
        else:
            if married:
                return self.women_kappa_breadwinner[n]+prefnoise*pt_factor
            else:
                return self.women_kappa_param[n]+prefnoise*pt_factor   

    def map_pt_kappa_v3_student(self,pt_factor,g):
        '''
        Opiskelijan työnteon haitta työajan ja sukupuolen mukaan.
        '''
        map_of_reduction=np.array([0/40,8/40,16/40,32/40,40/40,48/40])
        n = (np.abs(map_of_reduction - pt_factor)).argmin()
        if g<3:
            return self.men_student_kappa_param[n]
        else:
            return self.women_student_kappa_param[n]

    def map_pt_kappa_TU(self,pt_factor,g):
        '''
        Trabandt-Uhlig

        self.x_kappa_fii is Frisch's elasticity for gender x
        self.x_kappa_pt is weight of effort for gender x
        '''
        if g<3:
            return self.men_kappa_pt*pt_factor**(1.0+1.0/self.men_kappa_fii)
        else:
            return self.women_kappa_pt*pt_factor**(1.0+1.0/self.women_kappa_fii)
        
    def log_get_downsalaryconst(self,age: float,g: int):
        '''
        Ikään liittyvä osaamisen heikkenemisen nopeus (palkka-alennus per askel) iän ja sukupuolen mukaan.
        '''
        if g < 3:
            if age < 30:
                return 0
            elif age < 40:
                return self.salary_const_down_men_30
            elif age < 50:
                return self.salary_const_down_men_40
            elif age < 60:
                return self.salary_const_down_men_50
            else:
                return self.salary_const_down_men_60
        else:
            if age < 30:
                return 0
            elif age < 40:
                return self.salary_const_down_women_30
            elif age < 50:
                return self.salary_const_down_women_40
            elif age < 60:
                return self.salary_const_down_women_50
            else:
                return self.salary_const_down_women_60
        

    def log_get_kappa(self,age: float,g: int,employment_state: int,pinkslip: bool,
                           pt_factor: float, children_under_3y: int, children_under_7y: int, married: int, 
                           spouse_state: int, prefnoise: float,has_spouse: bool=False) -> float:
        '''
        Returns the kappa parameter based on the given inputs.
        '''
        # kappa tells how much person values free-time
        if g<3: # miehet
            #kappa_kokoaika = self.men_kappa_fulltime
            mu_scale_work_before = self.men_mu_scale_kokoaika_before * pt_factor
            mu_scale_work_after = self.men_mu_scale_kokoaika_after * pt_factor

            mu_age = self.men_mu_age
            if employment_state in {1,10,8,9}:
                kappa_tyo = self.map_pt_kappa_v3(pt_factor,g,prefnoise,married)
                #print('kappa_tyo',kappa_tyo,prefnoise)
            #elif employment_state in {12}:
            #    kappa_tyo = self.map_pt_kappa_v3_student(pt_factor,g)
            else:
                kappa_tyo = 0

            if children_under_7y>0 and employment_state in {1,10}:
                if children_under_3y>0:
                    if married == 0:
                        kappa_tyo += -self.men_kappa_under_3y_single * pt_factor 
                    else:
                        kappa_tyo += -self.men_kappa_under_3y * pt_factor 
                else:
                    if married == 0:
                        kappa_tyo += -self.men_kappa_under_7y_single * pt_factor 
                    else:
                        kappa_tyo += -self.men_kappa_under_7y * pt_factor 

            kappa_hoitovapaa = self.men_kappa_hoitovapaa
            kappa_ve = self.men_kappa_ve
            kappa_pinkslip_putki = self.men_kappa_pinkslip_putki
            if age >= 55:
                kappa_pinkslip = self.men_kappa_pinkslip_elderly
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_elderly
            elif age > 25:
                kappa_pinkslip = self.men_kappa_pinkslip_middle
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_middle
            else:
                kappa_pinkslip = self.men_kappa_pinkslip_young
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_young_tmtuki

            # spouse retired => main has no qualms with exiting work force
            if married>0 and spouse_state in {2,3}: # disab included
                kappa_ve += self.men_kappa_ve_spouse

        else: # naiset
            # women_kappa_fulltime
            mu_scale_work_before = self.women_mu_scale_kokoaika_before * pt_factor 
            mu_scale_work_after = self.women_mu_scale_kokoaika_after * pt_factor 
            mu_age = self.women_mu_age

            if employment_state in {1,10,8,9}:
                kappa_tyo = self.map_pt_kappa_v3(pt_factor,g,prefnoise,married)
            #elif employment_state in {12}:
            #    kappa_tyo = self.map_pt_kappa_v3_student(pt_factor,g)
            else:
                kappa_tyo = 0

            # vain naisille lapsipenalty
            if children_under_7y>0 and employment_state in {1,10}:
                if children_under_3y>0:
                    if married == 0:
                        kappa_tyo += -self.women_kappa_under_3y_single * pt_factor 
                    else:
                        kappa_tyo += -self.women_kappa_under_3y * pt_factor 
                else:
                    if married == 0:
                        kappa_tyo += -self.women_kappa_under_7y_single * pt_factor 
                    else:
                        kappa_tyo += -self.women_kappa_under_7y * pt_factor 

            kappa_hoitovapaa = self.women_kappa_hoitovapaa
            kappa_ve = self.women_kappa_ve
            kappa_pinkslip_putki = self.women_kappa_pinkslip_putki
            if age>=55:
                kappa_pinkslip = self.women_kappa_pinkslip_elderly
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_elderly
            elif age>25:
                kappa_pinkslip = self.women_kappa_pinkslip_middle
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_middle
            else:
                kappa_pinkslip = self.women_kappa_pinkslip_young
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_young_tmtuki

            # spouse retired => main has no qualms with exiting work force
            if married>0 and spouse_state in {2,3}: # disab included
                kappa_ve += self.women_kappa_ve_spouse

        if pinkslip: # irtisanottu
            kappa_pinkslip = 0 # irtisanotuille ei vaikutuksia
            kappa_pinkslip_putki = 0
            kappa_pinkslip_tmtuki = 0

        if age>mu_age and employment_state in {1,8,9,10}:
            mage_after=max(0,age-self.min_retirementage)
            mage_before=max(0,min(self.min_retirementage,age)-min(self.min_retirementage,mu_age))
            if employment_state in {1,9}:
                kappa_tyo += -mu_scale_work_before * mage_before -mu_scale_work_after * mage_after
            elif employment_state in {8,10}:
                kappa_tyo += -mu_scale_work_before * mage_before -mu_scale_work_after * mage_after

        if employment_state in {1,9}:
            kappa = kappa_tyo
        elif employment_state in {8,10}:
            kappa = kappa_tyo
        elif employment_state in {0}:
            if age > self.min_tyottputki_ika - self.apvkesto500:
                kappa = kappa_pinkslip_putki 
            else:
                kappa = kappa_pinkslip
        elif employment_state in {4}:
            kappa = kappa_pinkslip_putki 
        elif employment_state in {13}:
            kappa = kappa_pinkslip_tmtuki
        elif employment_state == 2: 
            kappa = kappa_ve 
        elif employment_state == 7:
            kappa = kappa_hoitovapaa
        elif employment_state == 11:
            kappa = 0 
        elif employment_state == 12:
            kappa = self.kappa_student  # + kappa_tyo
        elif employment_state in {14}:
            kappa = self.kappa_svpaivaraha 
        else: # states 3, 5, 6, 15
            kappa = 0 

        '''
        Penalty for both spouses being on parental leaves at the same time
        '''
        if employment_state in {5,6,7} and spouse_state in {5,6,7}:
            kappa += self.both_kappa_hoitovapaa

        if has_spouse and employment_state not in {15} and spouse_state not in {15}:
            kappa += math.log(0.5) # scales consumption slightly higher for couples: math.log(c/2) = math.log(c) - math.log(2) -> math.log(c) - math.log(1.5)

        return kappa

    def log_utility(self,income: float,employment_state: int,age: float,g: int=0,pinkslip: bool=False,prefnoise: float=0,
                    spouse:bool=False,debug: bool=False,pt_factor: float=0,children_under_3y: int=0,children_under_7y: int=0,spouse_empstate: int=-1):
        '''
        Log-utiliteettifunktio muokattuna lähteestä Määttänen, 2013 & Hakola & Määttänen, 2005

        Tulot _income_ ovat vuositasolla, jotta askelpituuden muutos ei vaikuta vapaa-aika-vakioihin
        Tämä versio on parametrisoitu optimoijaa varten

        nettotulot skaalataan palkkojen kasvulla
        tällöin eri vuosien utiliteetit ovat samassa skaalassa
        '''

        if employment_state in {15,16}: # kuollut; ulkomailla olevan hyöty lasketaan abroad_utility_inputs-syötteillä (tila 1 tai 2)
            return 0,0

        kappa = self.log_get_kappa(age,g,employment_state,pinkslip,pt_factor,children_under_3y,children_under_7y,spouse,spouse_empstate,prefnoise,has_spouse=spouse)

        # hyöty/score
        #
        # housing:ia ei ole eroteltu muusta kulutuksesta. Tässä on kehittämisen paikka.
        # esim. wc + (1-w)h olisi perusteltu
        #
        u=math.log(income/self.salaryinflationfactor)+kappa
        equ=(income/self.salaryinflationfactor)*math.exp(kappa)

        if math.isinf(u) and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        if income<1 and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        return u/self.log_utility_scale,equ # tulot ovat vuositasolla, skaalataan hyöty välille 0,1


    def CRRA(self,net: float):
        '''
        Isoelastic utility function
        A common setting is self.CRRA_eta=1.5
        When CRRA_eta==1.0, it reduces to log utility
        '''
        return ((net)**(1.0-self.CRRA_eta)-1.0)/(1-self.CRRA_eta)

    def CRRA_utility(self,income: float,employment_state: int,age,g=0,pinkslip: bool = False,prefnoise=0,spouse=0,debug=False,spouse_empstate=-1,pt_factor=0,children_under_3y=0,children_under_7y=0):
        '''
        CRRA-utiliteettifunktio

        Tulot _income_ ovat vuositasolla, jotta askelpituuden muutos ei vaikuta vapaa-aika-vakioihin
        Tämä versio on parametrisoitu optimoijaa varten
        '''

        if employment_state in {15,16}: # kuollut; ulkomailla olevan hyöty lasketaan abroad_utility_inputs-syötteillä (tila 1 tai 2)
            return 0,0

        kappa = self.log_get_kappa(age,g,employment_state,pinkslip,pt_factor,children_under_3y,children_under_7y,spouse,spouse_empstate,prefnoise)

        # hyäty/score
        u = self.CRRA(income/self.salaryinflationfactor)+kappa
        equ=(income/self.salaryinflationfactor)*math.exp(kappa)

        if math.isinf(u) and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        if income<1 and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        return u/20,equ # tulot ovat vuositasolla, mutta skaalataan hyäty

    def set_parameters(self,**kwargs):
        '''
        Lukee ympäristön asetukset avainsanoista (etuusmoduuli, vuosi, työttömyysturvan ja eläkkeiden valinnat).
        '''
        if 'kwargs' in kwargs:
            kwarg=kwargs['kwargs']
        else:
            kwarg=kwargs

        kwarg['include_joustavahoitoraha']=True

        for key, value in kwarg.items():
            if key=='ben':
                if value is not None:
                    if value=='benefitsHO':
                        self.custom_ben = fin_benefits.BenefitsHO
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    elif value=='BenefitsPuoliväliriihi2025':
                        self.custom_ben = fin_benefits.BenefitsPuoliväliriihi2025
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    elif value=='benefits':
                        self.custom_ben=fin_benefits.Benefits
                    elif value=='basicIncomeBenefits':
                        self.custom_ben = fin_benefits.BasicIncomeBenefits
                    elif value=='benefitsYleistuki':
                        self.custom_ben = fin_benefits.BenefitsYleistuki
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    else:
                        print('ERROR: unknown ben')
            if key=='step':
                if value is not None:
                    self.timestep=value
            elif key=='retage70':
                if value is not None:
                    self.retage70 = value
            elif key=='eak70':
                if value is not None:
                    self.eak70 = value
            elif key=='tulevaaika70':
                if value is not None:
                    self.tulevaaika70 = value
            elif key=='marriage_prefnoise_beta':
                if value is not None:
                    self.marriage_prefnoise_beta=value
            elif key=='pinkslip_prefnoise_beta':
                if value is not None:
                    self.pinkslip_prefnoise_beta=value
            elif key=='outsider_prefnoise_beta':
                if value is not None:
                    self.outsider_prefnoise_beta=value
            elif key=='mortplot':
                if value is not None:
                    self.mortplot=value
            elif key=='silent':
                if value is not None:
                    self.silent=value
            elif key=='include_emtr':
                if value is not None:
                    self.include_emtr=value
            elif key=='sv_onset_factor_63_65':
                if value is not None:
                    self.sv_onset_factor_63_65=value
            elif key=='tk_factor':
                if value is not None:
                    self.tk_factor=value
            elif key=='couple_equivalence_scale':
                if value is not None:
                    self.couple_equivalence_scale=value
            elif key=='unemp_limit_reemp':
                if value is not None:
                    self.unemp_limit_reemp=value
            elif key=='mortstop':
                if value is not None:
                    self.mortstop=value
            elif key=='gamma':
                if value is not None:
                    self.annual_gamma=value
            elif key=='use_sigma_reduction':
                if value is not None:
                    self.use_sigma_reduction=value
            elif key=='train':
                if value is not None:
                    self.train=value
            elif key=='min_age':
                if value is not None:
                    self.min_age=value
            elif key=='max_age':
                if value is not None:
                    self.max_age=value
            elif key=='min_retirementage':
                if value is not None:
                    self.min_retirementage:float=value
            elif key=='max_retirementage':
                if value is not None:
                    self.max_retirementage:int=value
            elif key=='mortality':
                if value is not None:
                    self.include_mort=value
            if key=='ansiopvraha_toe':
                if value is not None:
                    self.ansiopvraha_toe=value
            elif key=='ansiopvraha_kesto500':
                if value is not None:
                    self.ansiopvraha_kesto500=value
            elif key=='ansiopvraha_kesto400':
                if value is not None:
                    self.ansiopvraha_kesto400=value
            elif key=='ansiopvraha_kesto300':
                if value is not None:
                    self.ansiopvraha_kesto300=value
            elif key=='perustulo':
                if value is not None:
                    self.perustulo=value
                    self.universalcredit=False
            elif key=='universalcredit':
                if value is not None:
                    self.perustulo=False
                    self.universalcredit=value
            elif key=='randomness':
                if value is not None:
                    self.randomness=value
            elif key=='pinkslip':
                if value is not None:
                    self.include_pinkslip=value
            elif key=='karenssi_kesto':
                if value is not None:
                    self.karenssi_kesto=value
            elif key=='include_putki':
                if value is not None:
                    self.include_putki=value
            #elif key=='include_preferencenoise':
            #    if value is not None:
            #        self.include_preferencenoise=value
            elif key=='plotdebug':
                if value is not None:
                    self.plotdebug=value
            #elif key=='preferencenoise_level':
            #    if value is not None:
            #        self.preferencenoise_std=value
            elif key=='additional_income_tax':
                if value is not None:
                    self.additional_income_tax=value
            elif key=='additional_income_tax_high':
                if value is not None:
                    self.additional_income_tax_high=value
            elif key=='additional_tyel_premium':
                if value is not None:
                    self.additional_tyel_premium=value
            elif key=='additional_kunnallisvero':
                if value is not None:
                    self.additional_kunnallisvero=value
            elif key=='scale_tyel_accrual':
                if value is not None:
                    self.scale_tyel_accrual=value
            elif key=='year':
                if value is not None:
                    self.year=value
            elif key=='scale_additional_tyel_accrual':
                if value is not None:
                    self.scale_additional_tyel_accrual=value
            elif key=='include_halftoe':
                if value is not None:
                    self.include_halftoe=value
            elif key=='porrasta_toe':
                if value is not None:
                    self.porrasta_toe=value
            elif key=='include_ove':
                if value is not None:
                    self.include_ove=value
            elif key=='include_immigration':
                if value is not None:
                    self.include_immigration=value
            elif key=='include_emigration':
                if value is not None:
                    self.include_emigration=value
            elif key=='deterministic':
                if value is not None:
                    self.include_ove=value

        if self.custom_ben is not None:
            self.ben = self.custom_ben(**kwargs)
        elif self.perustulo:
            self.ben = fin_benefits.BasicIncomeBenefits(**kwargs)
        elif self.universalcredit:
            self.ben = fin_benefits.BenefitsUC(**kwargs)
        else:
            self.ben = fin_benefits.Benefits(**kwargs)

    def set_utility_params(self,**kwargs):
        '''
        Lukee hyötyfunktion parametrit avainsanoista (kappa-termit, ikäkertoimet).
        '''
        if 'kwargs' in kwargs:
            kwarg=kwargs['kwargs']
        else:
            kwarg={}

        for key, value in kwarg.items():
            if key=='men_kappa_fulltime':
                if value is not None:
                    self.men_kappa_fulltime=value
            elif key=='women_kappa_fulltime':
                if value is not None:
                    self.women_kappa_fulltime=value
            elif key=='men_mu_scale':
                if value is not None:
                    self.men_mu_scale=value
            elif key=='women_mu_scale':
                if value is not None:
                    self.women_mu_scale=value
            elif key=='men_mu_age':
                if value is not None:
                    self.men_mu_age=value
            elif key=='women_mu_age':
                if value is not None:
                    self.women_mu_age=value
            elif key=='men_kappa_osaaika':
                if value is not None:
                    self.men_kappa_osaaika=value
            elif key=='women_kappa_osaaika':
                if value is not None:
                    self.women_kappa_osaaika=value
            elif key=='men_kappa_hoitovapaa':
                if value is not None:
                    self.men_kappa_hoitovapaa=value
            elif key=='women_kappa_hoitovapaa':
                if value is not None:
                    self.women_kappa_hoitovapaa=value
            elif key=='men_kappa_ve':
                if value is not None:
                    self.men_kappa_ve=value
            elif key=='women_kappa_ve':
                if value is not None:
                    self.women_kappa_ve=value
            elif key=='kappa_pinkslip':
                if value is not None:
                    self.kappa_pinkslip=value

    def map_age(self,age: float,start_zero: bool=False):
        '''
        Iän muunto aika-askeleen indeksiksi (min_age = 0, tai start_zero: ikä 0 = 0).
        '''
        if start_zero:
            return round((age)*self.inv_timestep)
        else:
            return round((age-self.min_age)*self.inv_timestep)


    ##############
    ### RESET ####
    ##############

    def reset(self,init: Optional[float] =None, seed: Optional[int] = None, options: Optional[dict] = None):
        '''
        Open AI-interfacen mukainen reset-funktio, joka nollaa laskennan alkutilaan
        '''
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        self.env_seed(move_seed=seed, init_seed=seed)

        self.init_state()
        self.steps_beyond_done = None

        if self.mortplot:
            self.plotdebug=False

        if self.plotdebug:
            self.render()

        statenames = self.states.get_state_name()
        if not np.logical_and(self.state >= self.low, self.state <= self.high).all():
            print('reset FAILED')
            for k in range(self.state.shape[0]):
                if np.logical_or(self.state[k] < self.low[k], self.state[k] > self.high[k]):
                    aa='*'
                else:
                    aa=''
                name=statenames[k]
                print(f'{aa} {k} {name}:',self.state[k],'dl =',self.state[k]-self.low[k],'dh =',self.high[k] - self.state[k],'[',self.low[k],';',self.high[k],']')

        info = {}

        return np.array(self.state,dtype=np.float32), info


    #############
    ### INITIAL STATE
    #############

    def get_initial_empstate(self,employment_state:int,old_wage:float=-1,next_wage:float=-1,pension:float=-1,age:float=-1,puoliso:int=0,toe58:float=0.0,):
        '''
        Alkutilan työhistoria ja työttömyysturvan muuttujat tilan ja iän mukaan; palauttaa tilan ja eläkkeen.
        '''
        if age<20:
            if employment_state==0:
                tyohist=1.0
                toe=0.0
                toekesto=1.0
                used_unemp_benefit=0.0
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=0
            elif employment_state==1:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==10:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==13:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
        else:
            if employment_state==0:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=self.rng_uniform(0.0,28/12)
                toekesto=toe
                used_unemp_benefit=self.rng_uniform(0.0,2.0)
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=self.rng_uniform(0.0,90_000.0)
            elif employment_state==13:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==10:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,30_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,40_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0

        if employment_state in {1,10}:
            unempwage=old_wage

        return employment_state,pension

    def get_wagereduction(self,employment_state,group,maxred=0.0,pink=False):
        '''
        Satunnainen alkuperäinen palkka-alennus alkutilan ja ryhmän mukaan; palauttaa alennuksen,
        irtisanottu-lipun ja tuntivalinnan.
        '''
        pink = pink
        wage_reduction = 0.0
        if employment_state==0: # työtön, ER
            wage_reduction=self.rng_uniform(0.0,0.20)
        elif employment_state==13: # työtön, tm-tuki
            wage_reduction=self.rng_uniform(0.0,0.20) # 20-70
        elif employment_state==1:
            if group in {0,3}:
                wage_reduction=self.rng_uniform(maxred,0.05) # 20-70
            else:
                wage_reduction=self.rng_uniform(maxred,0.05) # 20-70
        elif employment_state in {5,6,7}:
            wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
            pink=True
        elif employment_state==10: # Parttime
            if group in {0,3}:
                wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
            else:
                wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
        elif employment_state==12: # opiskelija
            if group in {0,3}:
                wage_reduction=self.rng_uniform(maxred,0.10)
            else:
                wage_reduction=self.rng_uniform(maxred,0.10)
        elif employment_state==11: # outsider
            if group in {0,3}:
                wage_reduction=self.rng_uniform(0.0,0.25) # 15-50
            else:
                wage_reduction=self.rng_uniform(0.0,0.25) # 15-50
        elif employment_state==3:
            wage_reduction=0.60
        elif employment_state==2:
            wage_reduction=0.60
        
        if employment_state==10: 
            main_pt_action=1 # alussa suurin osa opiskelijoita
        elif employment_state==1:
            main_pt_action=1
        else:
            main_pt_action=0

        return wage_reduction,pink,main_pt_action    

    def get_initial_state(self,puoliso: int,is_spouse:bool=False,initialage: float=18,main_g: int=0,immigrant: bool=False,
                          ulkomaalaistausta: bool=False): # init_g: int=-1
        '''
        Alusta tila

        tässä satunnaisuus peräisin random -kirjastosta, kaikkialla muualla np.random -kirjastosta
        random-alustus koskee siten vain alkutilaa, np.random-alustus muuta

        immigrant: maahanmuuttaja saapuu iässä initialage ilman työhistoriaa Suomessa (eläke, toe, työura nollia);
        lähtötila arvotaan get_immigrant_initial_weights_v12:n mukaan.
        Lasten määrä saapuessa on nolla (FIXME).
        '''
        
        if initialage is None:
            age = int(self.min_age)
        else:
            age = initialage

        pension=0
        time_in_state=0
        pink=False
        toe=0
        toekesto=0
        tyohist=0
        wage_reduction=0
        used_unemp_benefit=0
        unemp_after_ra=0
        unempwage=0
        unempwage_basis=0
        children_under3=0
        children_under7=0
        children_under18=0
        alkanut_ansiosidonnainen=False
        toe58=False
        unemp_benefit_left=0
        ove_paid=False
        kassanjasenyys=False
        paid_pension=0
        kansanelake=0
        tyoelake_maksussa=0
        main_pt_action=1
        main_paid_wage=0
        basis_wage=0
        karenssia_jaljella=0
        humancapital = 0

        if is_spouse:
            gender=1
            # puolisokandidaatin ryhmä: q(h|g) kalibroitu IPF:llä (Rates.calibrate_marriage_ipf),
            # säilyttää homogamian ja naisten ryhmäjakauman
            # ulkomaalaistaustaisella puolisolla oma koulutusjakauma (seka-parissa ehdollistettu suomalaistaustaisen ryhmään)
            group = self.rng_choice(np.array([3,4,5],dtype=int),self.spouse_draw_by_background[bool(ulkomaalaistausta)][main_g,:])
        else:
            gender=0
            group=self.rng_choice(np.array([0,1,2],dtype=int),self.group_weights_by_background[bool(ulkomaalaistausta)][0,:])

        if immigrant:
            employment_state=self.rng_choice(np.array([13,0,1,10,3,11,12],dtype=int),self.rates.get_immigrant_initial_weights_v12(age))
        else:
            employment_state=self.rng_choice(np.array([13,0,1,10,3,11,12],dtype=int),self.initial_weights[group,:])

        self.init_infostate(age=age,spouse=is_spouse)

        initial_salary=None

        # set up salary for the entire career
        if is_spouse:
            self.wages_spouse.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)
        else:
            self.wages_main.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)

        maxred = self.get_min_wagereduction(group)
        wage_reduction,pink,main_pt_action = self.get_wagereduction(employment_state,group,maxred=maxred,pink=pink)

        if is_spouse:
            old_wage = self.get_spousewage(age,wage_reduction)
        else:
            old_wage = self.get_wage(age,wage_reduction)

        next_wage=old_wage

        main_paid_wage,main_pt_factor,_ = self.get_paid_wage(old_wage,employment_state,main_pt_action,old_wage,0)

        employment_state,pension = self.get_initial_empstate(employment_state,old_wage,next_wage,pension,age,puoliso,toe58)

        unemp_benefit_left = self.comp_unempdays_left(used_unemp_benefit,tyohist,age,toe,employment_state,alkanut_ansiosidonnainen,toe58,toe)

        # set up unemp fund membership
        if employment_state in {0,4}:
            self.set_kassanjasenyys(1)
            kassanjasenyys=True
        else:
            sattuma = self.np_random.random()
            t=round((age-self.min_age)/self.timestep)

            toissa = self.initial_weights[group,2]+self.initial_weights[group,3] # kokoaika + osa-aika
            osuus = self.kassanjasenyys_rate[t]
            if employment_state in {1,10}:
                if osuus > toissa:
                    self.set_kassanjasenyys(1)
                else:
                    rate = osuus / toissa 
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 
            else:
                if osuus > toissa:
                    rate = osuus - toissa
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 

            kassanjasenyys = bool(self.get_kassanjasenyys())

        lleft = self.comp_life_left(group,age)
        until_disab = self.comp_until_disab(group,age,employment_state)
        until_student = self.comp_time_to_study(employment_state,age,group)
        prefnoise = self.draw_prefnoise(group)
        until_outsider = self.comp_time_to_outsider(employment_state,age,group,False,prefnoise=prefnoise)

        return employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,main_pt_action,main_paid_wage,basis_wage,\
            lleft,until_disab,until_student,until_outsider,karenssia_jaljella,humancapital,prefnoise


    def update_prefnoise(self,prefnoise,g) -> float:
        '''
        Työllisyyspreferenssin AR(1)-päivitys yhdelle neljännekselle
        '''
        if g<3:
            return min(0.65,max(-0.65,self.preferencenoise_men_rho * prefnoise + self.np_random.normal(loc=0.0,scale=self.preferencenoise_men_std)))
        else:
            return min(0.65,max(-0.65,self.preferencenoise_women_rho * prefnoise + self.np_random.normal(loc=0.0,scale=self.preferencenoise_women_std)))

    def draw_prefnoise(self,g) -> float:
        '''
        Henkilökohtainen työllisyyspreferenssin hajonta alkutilassa.
        Symmetrinen leikkaus (±0.65), joten keskiarvo on nolla sekä miehille että naisille.
        '''
        if g<3:
            x = min(0.65,max(-0.65,self.np_random.normal(loc=0.0,scale=self.preferencenoise_men_ini_std)))
            return x
        elif g<6:
            x = min(0.65,max(-0.65,self.np_random.normal(loc=0.0,scale=self.preferencenoise_women_ini_std)))
            return x
        else:
            raise ValueError(f'Unknown group {g} for preference noise')

    def init_state(self):

        '''
        Arpoo episodin alkutilan: parisuhde, molempien henkilöiden lähtötilat ja ajastimet; koodaa tilavektoriksi.
        '''
        if self.randomness:
            rn = self.np_random.random()
        else:
            rn = 0

        # maahanmuuttaja: kotitalous saapuu iässä 18-64 (demography-gitin nettomuuton ikäjakauma), ei työhistoriaa
        # maastamuuton kanssa (include_emigration) osuus ja saapumisikä get_migration_v12:sta, saapuminen ikävuoden a aikana (a, a+1];
        # lisäksi osa 18-vuotiaana aloittavista on ulkomailla syntyneitä (ulkomaalaistausta: ei paluumuuttoa)
        immigrant = False
        ulkomaalaistausta = False
        initialage = self.min_age
        if self.include_immigration and self.randomness and self.np_random.random() < self.immigration_share:
            immigrant = True
            ulkomaalaistausta = True
            a = self.rng_choice(self.immigration_ages,self.immigration_probs)
            if self.include_emigration:
                initialage = float(a) + self.timestep*int(self.np_random.integers(1,round(1/self.timestep)+1))
            else:
                initialage = float(a) + self.timestep*int(self.np_random.integers(0,round(1/self.timestep))) # saapuminen vuoden aikana
        elif self.include_immigration and self.include_emigration and self.randomness and self.np_random.random() < self.immigrant18_share:
            ulkomaalaistausta = True
        # seka-pari: kantaväestön kotitalouden puoliso on ulkomaalaistaustainen todennäköisyydellä mixed_couple_share
        # (sama puoliso säilyy erojen ja uusien liittojen yli, joten tausta koskee kaikkia myöhempiä puolisoita)
        spouse_ulkomaalaistausta = ulkomaalaistausta
        if not ulkomaalaistausta and self.randomness and self.mixed_couple_share > 0 \
                and self.np_random.random() < self.mixed_couple_share:
            spouse_ulkomaalaistausta = True

        if self.rates.get_initial_marriage_ratio_v12(initialage,immigration=immigrant)>rn:
            puoliso=True
        else:
            puoliso=False

        employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,\
            main_pt_action,main_paid_wage,main_basis_wage,main_life_left,main_until_disab,\
            main_until_student,main_until_outsider,main_karenssia_jaljella,main_humancapital,main_prefnoise\
             = self.get_initial_state(puoliso,is_spouse=False,initialage=initialage,immigrant=immigrant,ulkomaalaistausta=ulkomaalaistausta)

        self.main_dis_wage5y=0
        self.spouse_dis_wage5y=0

        spouse_empstate,spouse_g,spouse_pension,spouse_old_paid_wage,_,spouse_time_in_state,puoliso_paid_pension,puoliso_pink,puoliso_toe,\
            puoliso_toekesto,puoliso_tyohist,puoliso_next_wage,\
            puoliso_used_unemp_benefit,spouse_wage_reduction,puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,\
            _,_,_,puoliso_unemp_benefit_left,puoliso_alkanut_ansiosidonnainen,puoliso_toe58,\
            puoliso_ove_paid,puoliso_kassanjasenyys,spouse_kansanelake,spouse_tyoelake_maksussa,\
            spouse_pt_action,spouse_paid_wage,spouse_basis_wage,spouse_life_left,spouse_until_disab,\
            spouse_until_student,spouse_until_outsider,spouse_karenssia_jaljella,spouse_humancapital,spouse_prefnoise\
             = self.get_initial_state(puoliso,is_spouse=True,main_g=group,initialage=initialage,immigrant=immigrant,
                                      ulkomaalaistausta=spouse_ulkomaalaistausta) # init_g=group

        until_child = self.comp_until_birth(spouse_g,age,children_under18,initial=True)
        time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,group,spouse_g,main_prefnoise)

        # tarvitseeko alkutilassa laskea muita tietoja uusiksi? ei kait

        if self.plotdebug:
            print(f'emp {employment_state} g {group} old_wage {old_wage} next_wage {next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'emp {spouse_empstate} g {spouse_g} old_wage {spouse_old_paid_wage} next_wage {puoliso_next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'main lf {main_life_left} years; ud {main_until_disab} y')
            print(f'spouse lf {spouse_life_left} years; ud {spouse_until_disab} y')
            print(f'until child {until_child} until marriage {time_to_marriage} until divorce {time_to_divorce}')

        self.pt_actions = (main_pt_action,spouse_pt_action)
        # henkilöt tilan koodausta varten (old_wage-paikka = p.wage, ks. state_encode_persons)
        main_p = Person(is_spouse=False,empstate=employment_state,g=group,pension=pension,wage=old_wage,tis=time_in_state,
            tyoelake_maksussa=tyoelake_maksussa,pinkslip=pink,toe=toe,toekesto=toekesto,tyoura=tyohist,next_wage=next_wage,
            used_unemp_benefit=used_unemp_benefit,wage_reduction=wage_reduction,unemp_after_ra=unemp_after_ra,unempwage=unempwage,
            unempwage_basis=unempwage_basis,pvr_jaljella=unemp_benefit_left,alkanut_ansiosidonnainen=alkanut_ansiosidonnainen,toe58=toe58,
            ove_paid=ove_paid,kansanelake=kansanelake,paid_wage=main_paid_wage,basis_wage=main_basis_wage,life_left=main_life_left,
            until_disab=main_until_disab,until_student=main_until_student,until_outsider=main_until_outsider,
            karenssia_jaljella=main_karenssia_jaljella,humancapital=main_humancapital,prefnoise=main_prefnoise)
        spouse_p = Person(is_spouse=True,g=spouse_g,empstate=spouse_empstate,wage=spouse_old_paid_wage,pension=spouse_pension,
            wage_reduction=spouse_wage_reduction,tyoelake_maksussa=spouse_tyoelake_maksussa,next_wage=puoliso_next_wage,
            used_unemp_benefit=puoliso_used_unemp_benefit,pvr_jaljella=puoliso_unemp_benefit_left,unemp_after_ra=puoliso_unemp_after_ra,
            unempwage=puoliso_unempwage,unempwage_basis=puoliso_unempwage_basis,alkanut_ansiosidonnainen=puoliso_alkanut_ansiosidonnainen,
            toe58=puoliso_toe58,toe=puoliso_toe,toekesto=puoliso_toekesto,tyoura=puoliso_tyohist,tis=spouse_time_in_state,
            pinkslip=puoliso_pink,ove_paid=puoliso_ove_paid,kansanelake=spouse_kansanelake,paid_wage=spouse_paid_wage,
            basis_wage=spouse_basis_wage,life_left=spouse_life_left,until_disab=spouse_until_disab,until_student=spouse_until_student,
            until_outsider=spouse_until_outsider,karenssia_jaljella=spouse_karenssia_jaljella,humancapital=spouse_humancapital,
            prefnoise=spouse_prefnoise)
        self.update_tyosuhde(main_p)
        self.update_tyosuhde(spouse_p)
        # Suomessa asumisaika 16 ikävuoden jälkeen: maahan saapuva aloittaa nollasta, muut ovat asuneet Suomessa 16-vuotiaasta
        # seka-parin ulkomaalaistaustainen puoliso aloittaa nollasta 18-vuotiaana (FIXME: saapumisikää ei mallinneta)
        main_p.asumisaika = spouse_p.asumisaika = 0.0 if immigrant else max(0.0,initialage-16.0)
        if spouse_ulkomaalaistausta and not ulkomaalaistausta:
            spouse_p.asumisaika = 0.0
        # ulkomaalaistausta tilaan (ei muutu episodin aikana); kotitalouden muuttokäyttäytyminen päähenkilön taustan mukaan
        main_p.ulkomaalaistausta = ulkomaalaistausta
        spouse_p.ulkomaalaistausta = spouse_ulkomaalaistausta
        # aika ensimmäiseen maastamuuttoon tulohetkestä (maahanmuuttajat) tai 18-vuotiaasta; parilla yhteinen ajastin
        time_to_abroad = self.draw_time_to_abroad(initialage,False,ulkomaalaistausta)
        spouse_time_to_abroad = time_to_abroad if puoliso else self.draw_time_to_abroad(initialage,False,spouse_ulkomaalaistausta)
        self.state = self.states.state_encode_persons(main_p,spouse_p,age,children_under3,children_under7,children_under18,
                                        kassanjasenyys,puoliso,time_to_marriage,time_to_divorce,until_child,
                                        time_to_abroad=time_to_abroad,spouse_time_to_abroad=spouse_time_to_abroad)

    #############
    ### RENDER
    ##############

    # state_decode_dict-avaimet, joiden nimi ei ole muotoa main_X / puoliso_X
    RENDER_KEYS = {
        False: dict(emp='main_emp',g='main_g',old_wage='main_wage',tyoura='main_tyohist',
                    unemp_left='main_unemp_left',pink='main_pink',prefnoise='main_prefnoise'),
        True: dict(emp='puoliso_tila',g='spouse_g',old_wage='puoliso_old_wage',tyoura='puoliso_tyoura',
                   unemp_left='puoliso_unemp_benefit_left',pink='puoliso_pinkslip',prefnoise='spouse_prefnoise'),
    }

    def render(self,mode: str='human',close:bool =False,done:bool =False,reward: Optional[float] =None,netto: Optional[float] =None,render_omat: bool=False,
                render_puoliso: bool=True,benq: Optional[dict] =None,netto_omat: Optional[float] =None,netto_puoliso: Optional[float] =None,p: Optional[np.ndarray] =None):
        '''
        Tulostus-rutiini: yksi rivi kummallekin henkilölle tilasta p (oletuksena nykyinen tila)
        '''
        d = self.states.state_decode_dict(self.state if p is None else p)

        if render_omat:
            print(self.render_person(d,spouse=False,reward=reward,netto=netto_omat))
        if render_puoliso:
            print(self.render_person(d,spouse=True,reward=reward,netto=netto_puoliso))
        if done:
            print('-'*103)

    def render_person(self,d: dict,spouse: bool,reward: Optional[float]=None,netto: Optional[float]=None) -> str:
        '''
        Yhden henkilön tilarivi state_decode_dict:n tuloksesta
        '''
        keys = self.RENDER_KEYS[spouse]
        prefix = 'puoliso_' if spouse else 'main_'
        def v(name):
            '''
            Hakee henkilön muuttujan tulostussanakirjasta (päähenkilön tai puolison avaimella).
            '''
            return d[keys[name]] if name in keys else d[prefix+name]

        emp = v('emp')
        other_emp = d['main_emp'] if spouse else d['puoliso_tila']
        pt_act = self.pt_actions[int(spouse)]
        next_paid_wage,pt_factor,_ = self.get_paid_wage(v('next_wage'),emp,pt_act,v('paid_wage'),v('time_in_state'))
        kappa = self.log_get_kappa(d['age'],v('g'),emp,v('pink'),pt_factor,d['children_under3'],d['children_under7'],d['puoliso'],other_emp,v('prefnoise'))

        if emp in {0,1,4,5,6,7,10,13,14}:
            var = f' wb {v("basis_wage"):.0f}'
        elif emp in {2,3,8,9}:
            var = f' pd_k {v("kansanelake"):.0f}'
        else:
            var = ''

        dead = '*' if emp==15 else ''
        married = '+' if d['puoliso'] else ''
        kassassa = '+' if d['kassanjasen'] else '-'
        who = 's' if spouse else 'm'

        out = f'{dead}{who}{married} {emp:2d} g {v("g"):d} a {d["age"]:.2f}'+\
            f' w {v("old_wage"):.0f} ({v("paid_wage"):.0f}) nw {v("next_wage"):.0f} ({next_paid_wage:.0f} #{pt_act:d})'+\
            f' red {v("wage_reduction"):.2f} tis {v("time_in_state"):.2f} kr {v("karenssia_jaljella"):.2f}'+\
            f' pen {v("pension"):.0f} pd_e {v("tyoelake_maksussa"):.0f}{var} ueb {v("used_unemp_benefit"):.2f}'+\
            f' toe {v("toe"):.2f}({v("toe58"):d}){kassassa} tk {v("toekesto"):.2f} ura {v("tyoura"):.2f}'+\
            f' uew {v("unempwage"):.0f} (b {v("unempwage_basis"):.0f}) ult {v("unemp_left"):.2f}'+\
            f' aa {v("alkanut_ansiosidonnainen"):d} ove {v("ove_paid"):d}'+\
            f' pk {v("pink"):d} hc {v("humancapital"):.1f} lf {v("life_left"):.1f} k {kappa:.2f}'

        if spouse:
            out += f' c{d["children_under3"]}/{d["children_under7"]}/{d["children_under18"]}'
        #if self.include_preferencenoise:
        out += f' pn {v("prefnoise"):.2f}'
        if reward is not None:
            out += f' r {reward:.4f}'
        if netto is not None:
            out += f' n {netto:.0f}'

        return out


    def __str__(self):
        '''
        Nykyinen tila samassa muodossa kuin render
        '''
        d = self.states.state_decode_dict(self.state)
        return 'omat: '+self.render_person(d,spouse=False)+'\npuoliso: '+self.render_person(d,spouse=True)

    def close(self):
        '''
        Ei käytässä
        '''

        self.infostate = None

        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def explain(self):
        '''
        Tulosta laskennan parametrit
        '''
        print('Parameters of life cycle:\ntimestep {}\ngamma {} ({} per anno)\nmin_age {}\nmax_age {}\nmin_retirementage {}\n'.format(self.timestep,self.gamma,self.gamma**(1.0/self.timestep),self.min_age,self.max_age,self.min_retirementage)+\
            f'max_retirementage {self.max_retirementage}\nansiopvraha_kesto300 {self.ansiopvraha_kesto300}\nansiopvraha_kesto400 {self.ansiopvraha_kesto400}\nansiopvraha_kesto500 {self.ansiopvraha_kesto500}\nansiopvraha_toe {self.ansiopvraha_toe}\n'+\
            f'karenssi_kesto {self.karenssi_kesto}\nmortality {self.include_mort}\nrandomness {self.randomness}\n'+\
            f'include_putki {self.include_putki}\ninclude_pinkslip {self.include_pinkslip}\n'+\
            f'perustulo {self.perustulo}\nsigma_reduction {self.use_sigma_reduction}\nplotdebug {self.plotdebug}\n'+\
            f'additional_tyel_premium {self.additional_tyel_premium}\nscale_tyel_accrual {self.scale_tyel_accrual}\ninclude_ove {self.include_ove}\n'+\
            f'unemp_limit_reemp {self.unemp_limit_reemp}\nmin_salary {self.min_salary}\n')

    def unempright_left(self,emp: int,tis: float,bu: float,ika: float,tyohistoria: float):
        '''
        Tilastointia varten lasketaan jäljellä olevat ansiosidonnaiset työttämyysturvapäivät
        '''
        if ika >= self.minage_500 and tyohistoria >= self.tyohistoria_vaatimus500:
            kesto = self.apvkesto500 #ansiopvraha_kesto500
        elif tyohistoria >= self.tyohistoria_vaatimus:
            kesto = self.apvkesto400 #ansiopvraha_kesto400
        else:
            kesto = self.apvkesto300 #ansiopvraha_kesto300

        #kesto=kesto/(12*21.5)
        #if irtisanottu<1 and time_in_state<self.karenssi_kesto: # karenssi, jos ei irtisanottu

        if emp==13:
            return tis
        else:
            return kesto-bu

    ###############################################
    ###
    ###    INFOSTATE
    ###
    ###############################################

    def init_inforate(self):
        '''
        Lataa kassaan liittymisen ja kassanjäsenyyden ikäkohtaiset osuudet.
        '''
        self.kassanjasenyys_joinrate,self.kassanjasenyys_rate = self.rates.get_kassanjasenyys_rate_v11()

    def init_infostate(self,lapsia: int=0,lasten_iat=np.zeros(15),lapsia_paivakodissa: int=0,age: int=18,spouse:bool =False):
        '''
        Alustaa kotitalouden historian (Infostate_v12: molempien henkilöiden PersonHistory, lapset, kassanjäsenyys).
        Kutsutaan kummankin henkilön alustuksessa; kumpikin kutsu tyhjentää koko kotitalouden historian.
        '''
        if getattr(self,'infostate',None) is None:
            self.infostate = Infostate_v12(self.n_time,self.min_age,self.timestep)
        self.infostate.reset()
        self.infostate.set_params(max_toe=self.max_toe,min_toewage=self.min_toewage,min_halftoewage=self.min_halftoewage,
            include_halftoe=self.include_halftoe,halftoe_nykytila=self.year>=2024,ansiopvraha_toe=self.ansiopvraha_toe,disabbasis_tmtuki=self.disabbasis_tmtuki,
            minage_500=self.minage_500,tyohistoria_vaatimus500=self.tyohistoria_vaatimus500,porrasta_toe=self.porrasta_toe,
            randomness=self.randomness,kassanjasenyys_joinrate=getattr(self,'kassanjasenyys_joinrate',None))

    def get_kassanjasenyys(self) -> bool:
        '''
        Kotitalouden kassanjäsenyys (Infostate_v12).
        '''
        return self.infostate.get_kassanjasenyys()

    def set_kassanjasenyys(self,value: int):
        '''
        Asettaa kotitalouden kassanjäsenyyden (Infostate_v12).
        '''
        self.infostate.set_kassanjasenyys(value)

    def comp_toe_wage_nykytila(self,hist: PersonHistory):
        '''
        Työssäoloehto ja sen ajan palkka nykysäännöillä (Infostate_v12).
        '''
        return self.infostate.comp_toe_wage_nykytila(hist)

    def comp_toe_wage_porrastus(self,hist: PersonHistory):
        '''
        Työssäoloehto ja sen ajan palkka porrastetuilla säännöillä (Infostate_v12).
        '''
        return self.infostate.comp_toe_wage_porrastus(hist)

    def comp_infostats(self,hist: PersonHistory,age: float):
        '''
        Työssäoloehto (self.comp_toe_wage: nykytila tai porrastus) ja työttömyysturvaan vaikuttavat lasten määrät
        '''
        toes,toekesto,wage = self.comp_toe_wage(hist)
        children_under3,children_under7,children_under18 = self.infostate.comp_children(age)
        return toes,toekesto,wage,children_under3,children_under7,children_under18

    ###############################################

    def test_swap(self,minage: float=18,maxage: float=70,n: int=100):
        '''
        Testi: satunnaisilla tiloilla, että puolisoiden vaihto tilavektorissa ja askeleen laskenta ovat yhtäpitäviä.
        '''
        r = self.randomness
        self.randomness=False
        self.silent=True

        print('**** Test swap')

        for k in range(n):
            self.plotdebug=False
            self.reset()
            self.plotdebug=True
            self.steps_beyond_done=None
            vec0 = self.states.random_init_state(minage=minage,maxage=maxage,rng=self.np_random)
            self.state=vec0
            action0=self.np_random.integers(0,self.n_actions)
            action1=self.np_random.integers(0,self.n_actions)
            ptaction0=self.np_random.integers(0,3)
            ptaction1=self.np_random.integers(0,3)
            a=np.array([action0,action1,ptaction0,ptaction1])
            print(a)
            _,r0,_,_,q0 = self.step(a)

            vec1 = self.states.swap_spouses(vec0)
            a=np.array([action1,action0,ptaction1,ptaction0])

            self.state=vec1
            self.steps_beyond_done=None
            _,r1,_,_,q1 = self.step(a)

            if not math.isclose(r0,r1):
                self.render(render_omat=True,render_puoliso=True)
                print('!!!! ERROR in swap, rewards not identical:')
                print(r0,r1)

            vec2 = self.states.swap_spouses(vec1)
            self.states.check_state_vec(vec0,vec2)
            if not math.isclose(r0,r1):
                self.render(render_omat=True,render_puoliso=True)
                crosscheck_print(q0,q1)
                print('\n----------')

        print('**** End swap')
        self.randomness=r

    #########################
    ### STATE ROUTINES
    #########################

    def get_minimal(self):
        '''
        Onko kyseessä minimaalinen malli (v12: ei).
        '''
        return False

    def get_timestep(self):
        '''
        Aika-askeleen pituus vuosina.
        '''
        return self.timestep

    def get_statenames(self):
        '''
        Tilastoinnin työmarkkinatilojen nimet indeksin mukaan (0-19; 16, 17 ja 19 = ilman työsuhdetta, 18 = ulkomailla, ks. stats_state).
        '''
        return ['Unemployed, earnings-related','Employed','Retired','Disabled','Unemployed, pipe','Motherleave','Fatherleave','Home care support','Retired, part-time work',
                'Retired, full-time work','Part-time word','Outsider','Student','Uneemployed, basic','Sickleave','Deceiced',
                'Motherleave, no job','Sickleave, no job','Abroad','Fatherleave, no job']

    def dim_action(self,state):
        '''
        Toimintojen lukumäärät tilan mukaan: (päähenkilö, puoliso, päähenkilön tunnit, puolison tunnit).
        '''
        emp,g,pension,raw_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,used_unemp_benefit,\
            wage_red,unemp_after_ra,unempwage,unempwage_basis,prefnoise,spouse_prefnoise,c3,c7,c18,\
            unemp_left,oikeus,toe58,ove_paid,jasen,\
            puoliso,puoliso_tila,spouse_g,puoliso_old_wage,spouse_pension,\
            spouse_wage_reduction,puoliso_paid_pension,puoliso_next_wage,\
            puoliso_used_unemp_benefit,puoliso_unemp_benefit_left,\
            puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,\
            puoliso_alkanut_ansiosidonnainen,puoliso_toe58,puoliso_toe,\
            puoliso_toekesto,puoliso_tyohist,spouse_time_in_state,puoliso_pink,puoliso_ove_paid,\
            kansanelake,spouse_kansanelake,tyoelake_maksussa,spouse_tyoelake_maksussa,\
            next_wage,main_paid_wage,spouse_paid_wage,main_wage_basis,spouse_wage_basis,\
            main_life_left,spouse_life_left,\
            main_until_disab,spouse_until_disab,time_to_marriage,time_to_divorce,until_child,\
            main_until_student,spouse_until_student,\
            main_until_outsider,spouse_until_outsider,\
            main_karenssia_jaljella,spouse_karenssia_jaljella,\
            _,_\
                 = self.states.state_decode(state)     

        if emp in {1,8,9,10}:
            n_acts=4
            n_pt_acts=3
        else:
            n_acts=4
            n_pt_acts=1

        if puoliso_tila in {1,8,9,10}:
            n_sp_acts=4
            n_sp_pt_acts=3
        else:
            n_sp_acts=4
            n_sp_pt_acts=1

        return (n_acts,n_sp_acts,n_pt_acts,n_sp_pt_acts)

    def set_state(self,state):
        '''
        Asettaa tilavektorin.
        '''
        self.state=state

    def get_state(self):
        '''
        Palauttaa tilavektorin.
        '''
        return self.state

    def get_retirementage(self) -> float:
        '''
        Alin vanhuuseläkeikä.
        '''
        return self.min_retirementage

    def get_n_states(self):
        '''
        returns number of the employment state & number of actions
        '''
        return self.n_stats_empl,[self.n_actions,3,self.n_actions,3] # tilastoinnin tilat 0-19 (stats_state)

    def get_lc_maxage(self) -> float:
        '''
        returns the version of life-cycle model's episodestate used
        '''
        return self.max_age

    def get_lc_version(self) -> int:
        '''
        returns the version of life-cycle model's episodestate used
        '''
        return 12

    def get_lc_twoperson(self) -> bool:
        '''
        tells whether state space represent one or two persons
        '''
        return True

    def get_mortstate(self) -> int:
        '''
        Kuolleen tilan indeksi (15).
        '''
        return 15

    def get_actions(self,action):
        '''
        Purkaa MultiDiscrete-toiminnon: työmarkkina-, säästö- ja tuntitoiminnot päähenkilölle ja puolisolle.
        '''
        emp_action=int(action[0])
        spouse_action=int(action[1])

        if self.include_savings:
            emp_savaction=int(action[4])
            spouse_savaction=int(action[5])
        else:
            emp_savaction=0
            spouse_savaction=0

        if self.include_parttimeactions:
            main_pt_action=int(action[2])
            spouse_pt_action=int(action[3])
        else:
            main_pt_action=0
            spouse_pt_action=0

        return emp_action,emp_savaction,main_pt_action,spouse_action,spouse_savaction,spouse_pt_action