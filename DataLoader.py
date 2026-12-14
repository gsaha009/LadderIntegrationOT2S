import os
import re
import sys
from datetime import datetime
import numpy as np
import ROOT
from glob import glob
#from util import *

import logging
logger = logging.getLogger('main')

class DataLoader:
    def __init__(self,
                 testinfo: dict,
                 fileinfo: dict,
                 **kwargs):
        """
          Description
        """
        self.testinfo = testinfo
        self.fileinfo = fileinfo
        self.outdir = kwargs.get("target", "../Output")
        self.dttag = kwargs.get("dttag", "")
        self.mask_noisy = kwargs.get("mask_noisy", False)
        self.mask_noise_level = kwargs.get("mask_noise_level", 15)

        self.in_ladder = self.fileinfo['ladder']
        self.in_kira = False if self.fileinfo['ladder'] else True #self.fileinfo['single_module_box']


    def __mask_noisy(self,arr):
        arr = np.array(arr)
        if self.mask_noisy:
            mask = arr > self.mask_noise_level
            return arr[~mask]
        else:
            return arr
        
    def __get_hist(self, root_ptr, **kwargs):
        hist = None
        namelist = kwargs.get("hnamelist", [])
        assert len(namelist) > 0, "list of histnames must not be empty"
        for name in namelist:
            hist  = root_ptr.Get(name)
            if isinstance(hist, (ROOT.TH1,ROOT.TH2)):
                break
        return hist


    def __get_hist_array(self, hist):
        hlist = []
        nbins = hist.GetNbinsX()
        for i in range(nbins):
            hlist.append([hist.GetBinContent(i+1),
                          hist.GetBinError(i+1)])
        #hist.delete()
        return hlist

    def __format_datetime(self, timestamps):
        readable_stamps = [datetime.fromtimestamp(ts) for ts in timestamps]
        formatted_stamps = [dt.strftime("%Y-%m-%d %H:%M:%S") for dt in readable_stamps]
        return formatted_stamps
    
    
    def __prepare_noise_data(self, root_ptr, ibrd, iopt, **kwargs):
        noise_dict = {}
        root_dir  = f"Detector/Board_{ibrd}/OpticalGroup_{iopt}"

        # Module level hists if any
        hname_mod = kwargs.get("hname_mod", [])
        hname_mod_bot = kwargs.get("hname_mod_bot", [])
        hname_mod_top = kwargs.get("hname_mod_top", [])

        
        hname_hb     = kwargs.get("hname_hb", [])
        hname_hb_bot = kwargs.get("hname_hb_bot", [])
        hname_hb_top = kwargs.get("hname_hb_top", [])

        hname_cbc     = kwargs.get("hname_cbc", [])
        hname_cbc_bot = kwargs.get("hname_cbc_bot", [])
        hname_cbc_top = kwargs.get("hname_cbc_top", [])
        
        cbc_level  = kwargs.get("cbc_level", True)
        noise_type = kwargs.get("noise_type", "") # strip or common
        


        if ("common" in noise_type) and (self.testinfo.get("check_common_noise") == True):
            #print(f"{root_dir}/D_B({ibrd})_{hname_mod}_OpticalGroup({iopt})")
            #print(f"{root_dir}/D_B({ibrd})_{hname_mod_bot}_OpticalGroup({iopt})")
            #print(f"{root_dir}/D_B({ibrd})_{hname_mod_top}_OpticalGroup({iopt})")

            hnames = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hname_mod]
            noise_hist_mod = self.__get_hist(root_ptr, hnamelist=hnames)
            noise_hist_mod_list = self.__get_hist_array(noise_hist_mod)
            noise_dict[f"{noise_type}_noise_module"] = noise_hist_mod_list

            hnames = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hname_mod_bot]
            noise_hist_mod_bot = self.__get_hist(root_ptr, hnamelist=hnames)
            noise_hist_mod_bot_list = self.__get_hist_array(noise_hist_mod_bot)
            noise_dict[f"{noise_type}_noise_module_bot"] = noise_hist_mod_bot_list

            hnames = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hname_mod_top]
            noise_hist_mod_top = self.__get_hist(root_ptr, hnamelist=hnames)
            noise_hist_mod_top_list = self.__get_hist_array(noise_hist_mod_top)
            noise_dict[f"{noise_type}_noise_module_top"] = noise_hist_mod_top_list
        
        #hb1 = 2*iopt
        #hb2 = 2*iopt+1

        for idx in range(2):
            hb = 2*iopt + idx

            hnames = [f"{root_dir}/Hybrid_{hb}/D_B({ibrd})_O({iopt})_{name}_Hybrid({hb})" for name in hname_hb]
            ch_noise_hist_hb = self.__get_hist(root_ptr, hnamelist=hnames)
            ch_noise_hist_hb_list = self.__get_hist_array(ch_noise_hist_hb)
            noise_dict[f"{noise_type}_noise_hb{idx}"] = {'allCBC': ch_noise_hist_hb_list}

            hnames = [f"{root_dir}/Hybrid_{hb}/D_B({ibrd})_O({iopt})_{name}_Hybrid({hb})" for name in hname_hb_bot]
            ch_noise_hist_hb_bot = self.__get_hist(root_ptr, hnamelist=hnames)
            ch_noise_hist_hb_bot_list = self.__get_hist_array(ch_noise_hist_hb_bot)
            noise_dict[f"{noise_type}_noise_hb{idx}_bot"] = {'allCBC': ch_noise_hist_hb_bot_list}

            hnames = [f"{root_dir}/Hybrid_{hb}/D_B({ibrd})_O({iopt})_{name}_Hybrid({hb})" for name in hname_hb_top]
            ch_noise_hist_hb_top = self.__get_hist(root_ptr, hnamelist=hnames)
            ch_noise_hist_hb_top_list = self.__get_hist_array(ch_noise_hist_hb_top)
            noise_dict[f"{noise_type}_noise_hb{idx}_top"] = {'allCBC': ch_noise_hist_hb_top_list}


            if cbc_level == True:
                for icbc in range(8):
                    hnames = [f"{root_dir}/Hybrid_{hb}/CBC_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc]
                    hnames = hnames + [f"{root_dir}/Hybrid_{hb}/Chip_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc]
                    ch_noise_distr_hb_cbc = self.__get_hist(root_ptr, hnamelist=hnames)
                    ch_noise_distr_hb_cbc_list = self.__get_hist_array(ch_noise_distr_hb_cbc)
                    noise_dict[f"{noise_type}_noise_hb{idx}"][f"CBC_{icbc}"] = ch_noise_distr_hb_cbc_list

                    hnames = [f"{root_dir}/Hybrid_{hb}/CBC_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc_bot]
                    hnames = hnames + [f"{root_dir}/Hybrid_{hb}/Chip_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc_bot]
                    ch_noise_distr_hb_bot_cbc = self.__get_hist(root_ptr, hnamelist=hnames)
                    ch_noise_distr_hb_bot_cbc_list = self.__get_hist_array(ch_noise_distr_hb_bot_cbc)
                    noise_dict[f"{noise_type}_noise_hb{idx}_bot"][f"CBC_{icbc}"] = ch_noise_distr_hb_bot_cbc_list

                    hnames = [f"{root_dir}/Hybrid_{hb}/CBC_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc_top]
                    hnames = hnames + [f"{root_dir}/Hybrid_{hb}/Chip_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc_top]
                    ch_noise_distr_hb_top_cbc = self.__get_hist(root_ptr, hnamelist=hnames)
                    ch_noise_distr_hb_top_cbc_list = self.__get_hist_array(ch_noise_distr_hb_top_cbc)
                    noise_dict[f"{noise_type}_noise_hb{idx}_top"][f"CBC_{icbc}"] = ch_noise_distr_hb_top_cbc_list

                    if "common" in noise_type:
                        #fit = ch_noise_distr_hb_cbc.GetFunction("chipFit")
                        #if not fit:
                        #    logger.warning("... Cannot find fit function 'chipFit' in histogram ... skipping ...")
                        #    continue
                        #params = {fit.GetParName(i):fit.GetParameters()[i] for i in range(fit.GetNpar())}

                        #fit_bot = ch_noise_distr_hb_bot_cbc.GetFunction("chipFit")
                        #params_bot = {fit_bot.GetParName(i):fit_bot.GetParameters()[i] for i in range(fit_bot.GetNpar())}

                        #fit_top = ch_noise_distr_hb_top_cbc.GetFunction("chipFit")
                        #params_top = {fit_top.GetParName(i):fit_top.GetParameters()[i] for i in range(fit_top.GetNpar())}

                        #noise_dict[f"{noise_type}_noise_hb{idx}"][f"CBC_{icbc}_fit_params"] = params
                        #noise_dict[f"{noise_type}_noise_hb{idx}_bot"][f"CBC_{icbc}_fit_params"] = params_bot
                        #noise_dict[f"{noise_type}_noise_hb{idx}_top"][f"CBC_{icbc}_fit_params"] = params_top
                        #from IPython import embed; embed(); exit()
                        pass
        return noise_dict



    def __prepare_pede_data(self, root_ptr, ibrd, iopt, **kwargs):
        pede_dict = {}
        root_dir  = f"Detector/Board_{ibrd}/OpticalGroup_{iopt}"

        hname_cbc     = kwargs.get("hname_cbc", [])
                
        #hb1 = 2*iopt
        #hb2 = 2*iopt+1

        for idx in range(2):
            pede_dict[f"pedestal_hb{idx}"] = {}
            hb = 2*iopt + idx
            for icbc in range(8):
                hnames = [f"{root_dir}/Hybrid_{hb}/CBC_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc]
                hnames = hnames + [f"{root_dir}/Hybrid_{hb}/Chip_{icbc}/D_B({ibrd})_O({iopt})_H({hb})_{name}_Chip({icbc})" for name in hname_cbc]
                ch_pede_distr_hb_cbc = self.__get_hist(root_ptr, hnamelist=hnames)
                ch_pede_distr_hb_cbc_list = self.__get_hist_array(ch_pede_distr_hb_cbc)
                pede_dict[f"pedestal_hb{idx}"][f"CBC_{icbc}"] = ch_pede_distr_hb_cbc_list
            
        return pede_dict



    def __get_extra_info(self, root_ptr, ibrd, iopt, **kwargs):
        mod_level_hist_dict = {}
        root_dir = f"Detector/Board_{ibrd}/OpticalGroup_{iopt}"

        hnames_lightYieldScan  = kwargs.get('h_lightYieldScan', ['VTRx_LightYieldScan'])
        hnames_eyeOpening_0p3  = kwargs.get('h_eyeOpening_0p3', ['LpGBT_EyeOpeningScan_Power_0.333333','LpGBT_EyeOpeningScan_Power_0,333333'])
        hnames_eyeOpening_0p6  = kwargs.get('h_eyeOpening_0p6', ['LpGBT_EyeOpeningScan_Power_0.666667','LpGBT_EyeOpeningScan_Power_0,666667'])
        hnames_eyeOpening_1p0  = kwargs.get('h_eyeOpening_1p0', ['LpGBT_EyeOpeningScan_Power_1.000000','LpGBT_EyeOpeningScan_Power_1,000000'])
        hnames_phaseAlignEff   = kwargs.get('h_phaseAlignEff',  ['CICtoLpGBT_PhaseAlignmentEfficiency'])
        hnames_foundPhaseDistr = kwargs.get('h_foundPhaseDistr',['CICtoLpGBT_FoundPhaseDistribution'])
        hnames_bestPhase       = kwargs.get('h_bestPhase',      ['CICtoLpGBT_BestPhase'])
        hnames_bertErrorRate   = kwargs.get('h_bertErrorRate',  ['BERTerrorRate'])
        hnames_bertTestedBitCounter = kwargs.get('h_bertTestedBitCounter',  ['BERTtestedBitCounter'])
        hnames_fecErrorCounter = kwargs.get('h_fecErrorCounter', ['FECerrorCounter'])

        #print(hnames_eyeOpening_0p3)
        
        #hname_lightYieldScan = kwargs.get('hname_lightYieldScan', f'D_B({ibrd})_VTRx_LightYieldScan_OpticalGroup({iopt})')
        #hname_eyeOpening_0p3 = kwargs.get('hname_eyeOpening_0p3', f'D_B({ibrd})_LpGBT_EyeOpeningScan_Power_0.333333_OpticalGroup({iopt})')
        #hname_eyeOpening_0p6 = kwargs.get('hname_eyeOpening_0p6', f'D_B({ibrd})_LpGBT_EyeOpeningScan_Power_0.666667_OpticalGroup({iopt})')
        #hname_eyeOpening_1p0 = kwargs.get('hname_eyeOpening_1p0', f'D_B({ibrd})_LpGBT_EyeOpeningScan_Power_1.000000_OpticalGroup({iopt})')
        #hname_phaseAlignEff  = kwargs.get('hname_phaseAlignEff',  f'D_B({ibrd})_CICtoLpGBT_PhaseAlignmentEfficiency_OpticalGroup({iopt})')
        #hname_foundPhaseDistr= kwargs.get('hname_foundPhaseDistr',f'D_B({ibrd})_CICtoLpGBT_FoundPhaseDistribution_OpticalGroup({iopt})')
        #hname_bestPhase      = kwargs.get('hname_bestPhase',      f'D_B({ibrd})_CICtoLpGBT_BestPhase_OpticalGroup({iopt})')
        #hname_bertErrorRate  = kwargs.get('hname_bertErrorRate',  f'D_B({ibrd})_BERTerrorRate_OpticalGroup({iopt})')

        hnames_lightYieldScan = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_lightYieldScan]
        hist_vtrx_light_yield_scan = self.__get_hist(root_ptr, hnamelist=hnames_lightYieldScan)
        hist_vtrx_light_yield_scan.SetDirectory(0)

        hnames_eyeOpening_0p3 = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_eyeOpening_0p3]
        hist_eye_opening_scan_0p3 = self.__get_hist(root_ptr, hnamelist=hnames_eyeOpening_0p3)
        hist_eye_opening_scan_0p3.SetDirectory(0)

        hnames_eyeOpening_0p6 = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_eyeOpening_0p6]
        hist_eye_opening_scan_0p6 = self.__get_hist(root_ptr, hnamelist=hnames_eyeOpening_0p6)
        hist_eye_opening_scan_0p6.SetDirectory(0)

        hnames_eyeOpening_1p0 = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_eyeOpening_1p0]
        hist_eye_opening_scan_1p0 = self.__get_hist(root_ptr, hnamelist=hnames_eyeOpening_1p0)
        hist_eye_opening_scan_1p0.SetDirectory(0)
        
        hnames_phaseAlignEff = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_phaseAlignEff]
        hist_phase_alignment_efficiency = self.__get_hist(root_ptr, hnamelist=hnames_phaseAlignEff)
        hist_phase_alignment_efficiency.SetDirectory(0)

        hnames_foundPhaseDistr = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_foundPhaseDistr]
        hist_found_phase_distribution = self.__get_hist(root_ptr, hnamelist=hnames_foundPhaseDistr)
        hist_found_phase_distribution.SetDirectory(0)

        hnames_bestPhase = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_bestPhase]
        hist_best_phase = self.__get_hist(root_ptr, hnamelist=hnames_bestPhase)
        hist_best_phase.SetDirectory(0)

        hnames_bertErrorRate = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_bertErrorRate]
        hist_bert_error_rate = self.__get_hist(root_ptr, hnamelist=hnames_bertErrorRate)
        hist_bert_error_rate.SetDirectory(0)

        hnames_bertTestedBitCounter = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_bertTestedBitCounter]
        hist_bertTestedBitCounter = self.__get_hist(root_ptr, hnamelist=hnames_bertTestedBitCounter)
        hist_bertTestedBitCounter.SetDirectory(0)

        hnames_fecErrorCounter = [f"{root_dir}/D_B({ibrd})_{name}_OpticalGroup({iopt})" for name in hnames_fecErrorCounter]
        hist_fecErrorCounter = self.__get_hist(root_ptr, hnamelist=hnames_fecErrorCounter)
        hist_fecErrorCounter.SetDirectory(0)

        
        
        #hist_vtrx_light_yield_scan = root_ptr.Get(f'{root_dir}/{hname_lightYieldScan}')
        #if not hist_vtrx_light_yield_scan: logger.warning(f"{hname_lightYieldScan} not found in {root_dir}")
        #hist_vtrx_light_yield_scan.SetDirectory(0)

        #hist_eye_opening_scan_0p3 = root_ptr.Get(f'{root_dir}/{hname_eyeOpening_0p3}')
        #if not hist_eye_opening_scan_0p3: logger.warning(f"{hname_eyeOpening_0p3} not found in {root_dir}")
        #hist_eye_opening_scan_0p3.SetDirectory(0)

        #hist_eye_opening_scan_0p6 = root_ptr.Get(f'{root_dir}/{hname_eyeOpening_0p6}')
        #if not hist_eye_opening_scan_0p6: logger.warning(f"{hname_eyeOpening_0p6} not found in {root_dir}")        
        #hist_eye_opening_scan_0p6.SetDirectory(0)

        #hist_eye_opening_scan_1p0 = root_ptr.Get(f'{root_dir}/{hname_eyeOpening_1p0}')
        #if not hist_eye_opening_scan_1p0: logger.warning(f"{hname_eyeOpening_1p0} not found in {root_dir}")
        #hist_eye_opening_scan_1p0.SetDirectory(0)

        #hist_phase_alignment_efficiency = root_ptr.Get(f'{root_dir}/{hname_phaseAlignEff}')
        #if not hist_phase_alignment_efficiency: logger.warning(f"{hname_phaseAlignEff} not found in {root_dir}")
        #hist_phase_alignment_efficiency.SetDirectory(0)

        #hist_found_phase_distribution = root_ptr.Get(f'{root_dir}/{hname_foundPhaseDistr}')
        #if not hist_found_phase_distribution: logger.warning(f"{hname_foundPhaseDistr} not found in {root_dir}")        
        #hist_found_phase_distribution.SetDirectory(0)

        #hist_best_phase = root_ptr.Get(f'{root_dir}/{hname_bestPhase}')
        #if not hist_best_phase: logger.warning(f"{hname_bestPhase} not found in {root_dir}")
        #hist_best_phase.SetDirectory(0)

        #hist_bert_error_rate = root_ptr.Get(f'{root_dir}/{hname_bertErrorRate}')
        #if not hist_bert_error_rate: logger.warning(f"{hname_bertErrorRate} not found in {root_dir}")
        #hist_bert_error_rate.SetDirectory(0)
        
        mod_level_hist_dict['VTRx_LightYieldScan'] = hist_vtrx_light_yield_scan
        mod_level_hist_dict['LpGBT_EyeOpeningScan_Power_0.33'] = hist_eye_opening_scan_0p3
        mod_level_hist_dict['LpGBT_EyeOpeningScan_Power_0.67'] = hist_eye_opening_scan_0p6
        mod_level_hist_dict['LpGBT_EyeOpeningScan_Power_1.00'] = hist_eye_opening_scan_1p0
        mod_level_hist_dict['CICtoLpGBT_PhaseAlignmentEfficiency'] = {
            f"Hybrid_0" : {
                "L1": hist_phase_alignment_efficiency.GetBinContent(1),
                "Stub0": hist_phase_alignment_efficiency.GetBinContent(2),
                "Stub1": hist_phase_alignment_efficiency.GetBinContent(3),
                "Stub2": hist_phase_alignment_efficiency.GetBinContent(4),
                "Stub3": hist_phase_alignment_efficiency.GetBinContent(5),
                "Stub4": hist_phase_alignment_efficiency.GetBinContent(6),                
            },
            f"Hybrid_1" : {
                "L1": hist_phase_alignment_efficiency.GetBinContent(7),
                "Stub0": hist_phase_alignment_efficiency.GetBinContent(8),
                "Stub1": hist_phase_alignment_efficiency.GetBinContent(9),
                "Stub2": hist_phase_alignment_efficiency.GetBinContent(10),
                "Stub3": hist_phase_alignment_efficiency.GetBinContent(11),
                "Stub4": hist_phase_alignment_efficiency.GetBinContent(12),
            },
        }
        mod_level_hist_dict['CICtoLpGBT_FoundPhaseDistribution'] = hist_found_phase_distribution
        mod_level_hist_dict['CICtoLpGBT_BestPhase'] = {
            f"Hybrid_0" : {
                "L1": hist_best_phase.GetBinContent(1),
                "Stub0": hist_best_phase.GetBinContent(2),
                "Stub1": hist_best_phase.GetBinContent(3),
                "Stub2": hist_best_phase.GetBinContent(4),
                "Stub3": hist_best_phase.GetBinContent(5),
                "Stub4": hist_best_phase.GetBinContent(6),                
            },
            f"Hybrid_1" : {
                "L1": hist_best_phase.GetBinContent(7),
                "Stub0": hist_best_phase.GetBinContent(8),
                "Stub1": hist_best_phase.GetBinContent(9),
                "Stub2": hist_best_phase.GetBinContent(10),
                "Stub3": hist_best_phase.GetBinContent(11),
                "Stub4": hist_best_phase.GetBinContent(12),
            },
        }
        
        mod_level_hist_dict['BERTerrorRateData'] = {
            f"Hybrid_0" : {
                "L1": hist_bert_error_rate.GetBinContent(1),
                "Stub0": hist_bert_error_rate.GetBinContent(2),
                "Stub1": hist_bert_error_rate.GetBinContent(3),
                "Stub2": hist_bert_error_rate.GetBinContent(4),
                "Stub3": hist_bert_error_rate.GetBinContent(5),
                "Stub4": hist_bert_error_rate.GetBinContent(6),                
            },
            f"Hybrid_1" : {
                "L1": hist_bert_error_rate.GetBinContent(7),
                "Stub0": hist_bert_error_rate.GetBinContent(8),
                "Stub1": hist_bert_error_rate.GetBinContent(9),
                "Stub2": hist_bert_error_rate.GetBinContent(10),
                "Stub3": hist_bert_error_rate.GetBinContent(11),
                "Stub4": hist_bert_error_rate.GetBinContent(12),
            },
        }

        mod_level_hist_dict['BERTerrorRate'] = hist_bert_error_rate
        mod_level_hist_dict['BERTtestedBitCounter'] = hist_bertTestedBitCounter
        mod_level_hist_dict['FECerrorCounter'] = hist_fecErrorCounter


        
        mod_level_hist_dict['CICtoLpGBT_PatternMatchingErrorRate'] = {}
        mod_level_hist_dict['CBCtoCIC_lockingEfficiency'] = {}
        mod_level_hist_dict['RegisterMatchingEfficiency'] = {}
        mod_level_hist_dict['SCurve'] = {}
        mod_level_hist_dict['ThresholdVsDelay'] = {}
        mod_level_hist_dict['BestThresholdAndDelay'] = {}

        
        for ihbidx,ihb in enumerate([2*iopt, 1+2*iopt]):
            hb = f"Hybrid_{ihb}"
            hb_ = f"Hybrid_{ihbidx}"
            hb_dir = f"{root_dir}/{hb}"
            hname_patternMatchingErrorRate_CICtoLpGBT = kwargs.get("hname_patternMatchingErrorRate_CICtoLpGBT", f'D_B({ibrd})_O({iopt})_CICtoLpGBT_PatternMatchingErrorRate_Hybrid({ihb})')

            hist_patternMatchingErrorRate = root_ptr.Get(f'{hb_dir}/{hname_patternMatchingErrorRate_CICtoLpGBT}')
            if not hist_patternMatchingErrorRate: logger.warning(f"{hname_patternMatchingErrorRate_CICtoLpGBT} not found in {hb_dir}")
            hist_patternMatchingErrorRate.SetDirectory(0)

            mod_level_hist_dict['CICtoLpGBT_PatternMatchingErrorRate'][hb_] = {
                "L1": hist_patternMatchingErrorRate.GetBinContent(1),
                "Stub0": hist_patternMatchingErrorRate.GetBinContent(2),
                "Stub1": hist_patternMatchingErrorRate.GetBinContent(3),
                "Stub2": hist_patternMatchingErrorRate.GetBinContent(4),
                "Stub3": hist_patternMatchingErrorRate.GetBinContent(5),
                "Stub4": hist_patternMatchingErrorRate.GetBinContent(6),
            }

            hname_lockingEfficiency = kwargs.get("hname_lockingEfficiency", f'D_B({ibrd})_O({iopt})_CBCtoCIC_LockingEfficiency_Hybrid({ihb})')

            hist_lockingEfficiency = root_ptr.Get(f'{hb_dir}/{hname_lockingEfficiency}')
            if not hist_lockingEfficiency: logger.warning(f"{hname_lockingEfficiency} not found in {hb_dir}")
            hist_lockingEfficiency.SetDirectory(0)
            
            mod_level_hist_dict['CBCtoCIC_lockingEfficiency'][hb_] = hist_lockingEfficiency


            hname_registerMatchingEfficiency = kwargs.get("hname_registerMatchingEfficiency", f'D_B({ibrd})_O({iopt})_RegisterMatchingEfficiency_Hybrid({ihb})')

            hist_registerMatchingEfficiency = root_ptr.Get(f'{hb_dir}/{hname_registerMatchingEfficiency}')
            if not hist_registerMatchingEfficiency: logger.warning(f"{hname_registerMatchingEfficiency} not found in {hb_dir}")
            hist_registerMatchingEfficiency.SetDirectory(0)
            
            temp = {}
            for ibin,item in enumerate([f'CBC{i}' for i in range(8)]+['CIC']):
                temp[item] = hist_registerMatchingEfficiency.GetBinContent(ibin+1)
            mod_level_hist_dict['RegisterMatchingEfficiency'][hb_] = temp

            temp_scurve = {}
            temp_thDelayScan = {}
            temp_thDelayBest = {}

            for icbc in range(8):
                cbc = f"CBC_{icbc}"
                cbc_dir = f'{hb_dir}/{cbc}'
                hname_scurve = kwargs.get("hname_scurve", f'D_B({ibrd})_O({iopt})_H({ihb})_SCurve_Chip({icbc})')
                hist_scurve = root_ptr.Get(f'{cbc_dir}/{hname_scurve}')
                if not hist_scurve: logger.warning(f'{hname_scurve} not found in {cbc_dir}')
                hist_scurve.SetDirectory(0)
                temp_scurve[cbc] = hist_scurve

                hname_delayScan = kwargs.get("hname_thresholdDelayScan", f'D_B({ibrd})_O({iopt})_H({ihb})_ThresholdVsDelayScan_Chip({icbc})')
                hist_delayScan = root_ptr.Get(f'{cbc_dir}/{hname_delayScan}')
                if not hist_delayScan: logger.warning(f'{hname_delayScan} not found in {cbc_dir}')

                nbins = hist_delayScan.GetNbinsX()
                x = []
                y = []
                yerr = []
                for i in range(nbins):
                    x.append(hist_delayScan.GetBinCenter(i+1))
                    y.append(hist_delayScan.GetBinContent(i+1))
                    yerr.append(hist_delayScan.GetBinError(i+1))
                temp_thDelayScan[cbc] = {'delay': x, 'th' : y, 'thErr': yerr}

                hname_delayBest = kwargs.get("hname_bestThresholdAndDelay", f'D_B({ibrd})_O({iopt})_H({ihb})_BestThresholdAndDelay_Chip({icbc})')
                hist_delayBest = root_ptr.Get(f'{cbc_dir}/{hname_delayBest}')
                if not hist_delayBest: logger.warning(f'{hname_delayBest} not found in {cbc_dir}')

                nbins = hist_delayBest.GetNbinsX()
                x = []
                y = []
                yerr = []
                for i in range(nbins):
                    x.append(hist_delayBest.GetBinCenter(i+1))
                    y.append(hist_delayBest.GetBinContent(i+1))
                    yerr.append(hist_delayBest.GetBinError(i+1))
                x = np.array(x)
                y = np.array(y)
                yerr = np.array(yerr)
                max_idx = np.argsort(y)[::-1][0]
                x_max = x[max_idx]
                y_max = y[max_idx]
                yerr_max = yerr[max_idx]
                temp_thDelayBest[cbc] = {'bestDelay': float(x_max),
                                         'bestThreshold' : float(y_max),
                                         'bestThresholdErr': float(yerr_max)}
                
                
                
            mod_level_hist_dict['SCurve'][hb_] = temp_scurve
            mod_level_hist_dict['ThresholdVsDelay'][hb_] = temp_thDelayScan
            mod_level_hist_dict['BestThresholdAndDelay'][hb_] = temp_thDelayBest
            
            
            # Delay scans
            
        return mod_level_hist_dict

        

    def __get_data_for_ladder(self, nboards, nopticals, root_file_info, module_info):
        main_noise_dict = {}

        root_file = root_file_info["tfile_main"]
        logger.info(f"==> ROOT File : {root_file}")
        dqm_file = root_file_info["tfile_dqm"]
        logger.info(f"==> DQM ROOT File : {dqm_file}")

        root_ptr = ROOT.TFile(root_file, "r")
        dqm_ptr  = ROOT.TFile(dqm_file, "r")
                
        # Iterating over nboards
        for ibrd in range(nboards):
            logger.info(f"BeBoard : {ibrd}")
            # Iterating over nOpticals
            for iopt in nopticals:
                logger.info(f"Optical Group : {iopt}")
                module_tag = module_info[f"board_{ibrd}_optical_{iopt}"]

                main_noise_dict[module_tag] = {}
            
                if self.testinfo.get("check_sensor_temperature") == True:
                    # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                    #              Sensor Temperature and timestamps from DQM ROOT file               #
                    # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                    dqm_dir = f"Detector/Board_{ibrd}/OpticalGroup_{iopt}"
                            
                    graph_temp = dqm_ptr.Get(f"{dqm_dir}/D_B({ibrd})_LpGBT_DQM_SensorTemp_OpticalGroup({iopt})")
                    get_point_x = lambda graph_temp : [graph_temp.GetPointX(i) for i in range(graph_temp.GetN())]
                    get_point_y = lambda graph_temp : [graph_temp.GetPointY(i) for i in range(graph_temp.GetN())]
                    time_stamps  = get_point_x(graph_temp)
                    sensor_temps = get_point_y(graph_temp)
                    
                    # Save the timestamp & temp in the dict
                    main_noise_dict[module_tag].update({"sensor_temps": sensor_temps})
                    main_noise_dict[module_tag].update({"time_stamps" : self.__format_datetime(time_stamps)})
                        
                else:
                    logger.warning("skip checking sensor temperature data")
                        

                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                #              Channel/STrip noise from the main results ROOT file                #
                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                strip_noise_dict = self.__prepare_noise_data(root_ptr,
                                                             ibrd,
                                                             iopt,
                                                             hname_hb=self.fileinfo['strip_noise_hname_hybrid_level'],
                                                             hname_hb_bot=self.fileinfo['strip_noise_hname_hybrid_level_bottom'],
                                                             hname_hb_top=self.fileinfo['strip_noise_hname_hybrid_level_top'],
                                                             hname_cbc=self.fileinfo['strip_noise_hname_chip_level'],
                                                             hname_cbc_bot=self.fileinfo['strip_noise_hname_chip_level_bottom'],
                                                             hname_cbc_top=self.fileinfo['strip_noise_hname_chip_level_top'],
                                                             cbc_level=True,
                                                             noise_type="strip")
                        
                main_noise_dict[module_tag].update(strip_noise_dict)
                        
                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                #                Common mode noise from the main results ROOT file                #
                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                if self.testinfo.get("check_common_noise") == True:
                    common_noise_dict = self.__prepare_noise_data(root_ptr,
                                                                  ibrd,
                                                                  iopt,
                                                                  hname_mod=self.fileinfo['common_noise_hname_module_level'],
                                                                  hname_mod_bot=self.fileinfo['common_noise_hname_module_level_bottom'],
                                                                  hname_mod_top=self.fileinfo['common_noise_hname_module_level_top'],
                                                                  hname_hb=self.fileinfo['common_noise_hname_hybrid_level'],
                                                                  hname_hb_bot=self.fileinfo['common_noise_hname_hybrid_level_bottom'],
                                                                  hname_hb_top=self.fileinfo['common_noise_hname_hybrid_level_top'],
                                                                  hname_cbc=self.fileinfo['common_noise_hname_chip_level'],
                                                                  hname_cbc_bot=self.fileinfo['common_noise_hname_chip_level_bottom'],
                                                                  hname_cbc_top=self.fileinfo['common_noise_hname_chip_level_top'],
                                                                  cbc_level=True,
                                                                  noise_type="common")
                            
                    main_noise_dict[module_tag].update(common_noise_dict)

                    # Temporarily disabled because a PreInt ROOT file lacks nHits_3sigma.
                    # #if self.testinfo.get("fit_simultaneous_common_noise") == True:
                    # common_3sigma_noise_dict = self.__prepare_noise_data(root_ptr,
                    #                                                      ibrd,
                    #                                                      iopt,
                    #                                                      hname_mod=self.fileinfo['common_noise_3sigma_hname_module_level'],
                    #                                                      hname_mod_bot=self.fileinfo['common_noise_3sigma_hname_module_level_bottom'],
                    #                                                      hname_mod_top=self.fileinfo['common_noise_3sigma_hname_module_level_top'],
                    #                                                      hname_hb=self.fileinfo['common_noise_3sigma_hname_hybrid_level'],
                    #                                                      hname_hb_bot=self.fileinfo['common_noise_3sigma_hname_hybrid_level_bottom'],
                    #                                                      hname_hb_top=self.fileinfo['common_noise_3sigma_hname_hybrid_level_top'],
                    #                                                      hname_cbc=self.fileinfo['common_noise_3sigma_hname_chip_level'],
                    #                                                      hname_cbc_bot=self.fileinfo['common_noise_3sigma_hname_chip_level_bottom'],
                    #                                                      hname_cbc_top=self.fileinfo['common_noise_3sigma_hname_chip_level_top'],
                    #                                                      cbc_level=True,
                    #                                                      noise_type="common_3sigma")

                    # main_noise_dict[module_tag].update(common_3sigma_noise_dict)

                            
                else:
                    logger.warning("skip checking common mode noise")


                if self.testinfo.get("check_pedestal") == True:
                    pede_dict = self.__prepare_pede_data(root_ptr,
                                                         ibrd,
                                                         iopt,
                                                         hname_cbc=self.fileinfo['pede_hname_chip_level'])
                    main_noise_dict[module_tag].update(pede_dict)
                else:
                    logger.info("skip checking pedestal info")
                    
                    
                if self.testinfo.get("check_extra") == True:
                    extra_dict = self.__get_extra_info(root_ptr,
                                                       ibrd,
                                                       iopt)
                    main_noise_dict[module_tag].update(extra_dict)
                else:
                    logger.info("skip checking extra info, like S-Curve, LightYieldScans, BERT etc.")
                    


        return main_noise_dict




    @staticmethod
    def __find_module_location(root_ptr, root_file, preferred_og):
        detector = root_ptr.GetDirectory("Detector")
        locations = []
        if detector:
            for board_key in detector.GetListOfKeys():
                board_match = re.fullmatch(r"Board_(\d+)", board_key.GetName())
                board = detector.GetDirectory(board_key.GetName()) if board_match else None
                if not board:
                    continue
                for group_key in board.GetListOfKeys():
                    group_match = re.fullmatch(r"OpticalGroup_(\d+)", group_key.GetName())
                    group = board.GetDirectory(group_key.GetName()) if group_match else None
                    if not group:
                        continue
                    og = int(group_match[1])
                    if group.GetDirectory(f"Hybrid_{2 * og}") and group.GetDirectory(f"Hybrid_{2 * og + 1}"):
                        locations.append((int(board_match[1]), og))

        if len(locations) == 1:
            return locations[0]
        if not locations:
            raise RuntimeError(f"No optical group with both hybrids under Detector in {root_file}")

        preferred = [location for location in locations if location[1] == preferred_og]
        if len(preferred) == 1:
            return preferred[0]
        raise RuntimeError(f"Ambiguous module location in {root_file}: {locations}")

    def __get_data_for_kira(self, nboards, nopticals, root_file_info):
        main_noise_dict = {}

        for mod_key, file_dict in root_file_info.items():
            from_db = False

            logger.info(f"Module : {mod_key}")
            
            root_file = file_dict["tfile_main"]
            logger.info(f"==> ROOT File : {root_file}")
            dqm_file = file_dict["tfile_dqm"]
            logger.info(f"==> DQM ROOT File : {dqm_file}")
            if dqm_file == root_file:
                logger.info(f"extracting environment temp : looks like files from DB")
                from_db = True
            else:
                logger.info("Not a potato converted file")
                    
            root_ptr = ROOT.TFile(root_file, "r")
            dqm_ptr  = ROOT.TFile(dqm_file, "r")
                
            ibrd, iopt = self.__find_module_location(root_ptr, root_file, file_dict.get("og"))
            logger.info(f"BeBoard : {ibrd}, Optical Group : {iopt}")
            module_tag = mod_key

            main_noise_dict[module_tag] = {}

            if self.testinfo.get("check_sensor_temperature") == True:
                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                #              Sensor Temperature and timestamps from DQM ROOT file               #
                # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
                dqm_dir = f"Detector/Board_{ibrd}/OpticalGroup_{iopt}"
                print(dqm_dir)
                #graph_temp = None
                graph_temp_name = ""
                print(f"from database: {from_db}")
                if not from_db:
                    graph_temp_name = f"{dqm_dir}/D_B({ibrd})_LpGBT_DQM_SensorTemp_OpticalGroup({iopt})"
                    print(graph_temp_name)
                    #graph_temp = dqm_ptr.Get(graph_temp_name)
                else :
                    #graph_temp = dqm_ptr.Get("Monitor/ENV_Temperature")
                    #if not isinstance(graph_temp, ROOT.TGraph):
                    #    graph_temp = dqm_ptr.Get("Monitor/ENV_temperature")
                    graph_temp_name = f"MonitorDQM/{dqm_dir}/D_B({ibrd})_LpGBT_DQM_SensorTemp_OpticalGroup({iopt})"
                    print(graph_temp_name)
                    #graph_temp = dqm_ptr.Get(f"MonitorDQM/{dqm_dir}/D_B({ibrd})_LpGBT_DQM_SensorTemp_OpticalGroup({iopt})")

                graph_temp = dqm_ptr.Get(graph_temp_name)
                if not isinstance(graph_temp, ROOT.TGraph):
                    raise RuntimeError("SensorTemp is not a Graph. Check again!")

                #from IPython import embed; embed()

                get_point_x = lambda graph_temp : [graph_temp.GetPointX(i) for i in range(graph_temp.GetN())]
                get_point_y = lambda graph_temp : [graph_temp.GetPointY(i) for i in range(graph_temp.GetN())]
                time_stamps  = get_point_x(graph_temp)
                sensor_temps = get_point_y(graph_temp)

                # Save the timestamp & temp in the dict
                main_noise_dict[module_tag].update({"time_stamps" : self.__format_datetime(time_stamps)})
                main_noise_dict[module_tag].update({"sensor_temps": sensor_temps})
            else:
                logger.warning("skip checking sensor temperature data")

            # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
            #              Channel/STrip noise from the main results ROOT file                #
            # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
            strip_noise_dict = self.__prepare_noise_data(root_ptr,
                                                         ibrd,
                                                         iopt,
                                                         hname_hb=self.fileinfo['strip_noise_hname_hybrid_level'],
                                                         hname_hb_bot=self.fileinfo['strip_noise_hname_hybrid_level_bottom'],
                                                         hname_hb_top=self.fileinfo['strip_noise_hname_hybrid_level_top'],
                                                         hname_cbc=self.fileinfo['strip_noise_hname_chip_level'],
                                                         hname_cbc_bot=self.fileinfo['strip_noise_hname_chip_level_bottom'],
                                                         hname_cbc_top=self.fileinfo['strip_noise_hname_chip_level_top'],
                                                         cbc_level=True,
                                                         noise_type="strip")

            main_noise_dict[module_tag].update(strip_noise_dict)

            # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
            #                Common mode noise from the main results ROOT file                #
            # $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$ #
            if self.testinfo.get("check_common_noise") == True:
                common_noise_dict = self.__prepare_noise_data(root_ptr,
                                                              ibrd,
                                                              iopt,
                                                              hname_mod=self.fileinfo['common_noise_hname_module_level'],
                                                              hname_mod_bot=self.fileinfo['common_noise_hname_module_level_bottom'],
                                                              hname_mod_top=self.fileinfo['common_noise_hname_module_level_top'],
                                                              hname_hb=self.fileinfo['common_noise_hname_hybrid_level'],
                                                              hname_hb_bot=self.fileinfo['common_noise_hname_hybrid_level_bottom'],
                                                              hname_hb_top=self.fileinfo['common_noise_hname_hybrid_level_top'],
                                                              hname_cbc=self.fileinfo['common_noise_hname_chip_level'],
                                                              hname_cbc_bot=self.fileinfo['common_noise_hname_chip_level_bottom'],
                                                              hname_cbc_top=self.fileinfo['common_noise_hname_chip_level_top'],
                                                              cbc_level=True,
                                                              noise_type="common")

                main_noise_dict[module_tag].update(common_noise_dict)

                # Temporarily disabled because a PreInt ROOT file lacks nHits_3sigma.
                # if self.testinfo.get("fit_simultaneous_common_noise") == True:
                #     common_3sigma_noise_dict = self.__prepare_noise_data(root_ptr,
                #                                                          ibrd,
                #                                                          iopt,
                #                                                          hname_mod=self.fileinfo['common_noise_3sigma_hname_module_level'],
                #                                                          hname_mod_bot=self.fileinfo['common_noise_3sigma_hname_module_level_bottom'],
                #                                                          hname_mod_top=self.fileinfo['common_noise_3sigma_hname_module_level_top'],
                #                                                          hname_hb=self.fileinfo['common_noise_3sigma_hname_hybrid_level'],
                #                                                          hname_hb_bot=self.fileinfo['common_noise_3sigma_hname_hybrid_level_bottom'],
                #                                                          hname_hb_top=self.fileinfo['common_noise_3sigma_hname_hybrid_level_top'],
                #                                                          hname_cbc=self.fileinfo['common_noise_3sigma_hname_chip_level'],
                #                                                          hname_cbc_bot=self.fileinfo['common_noise_3sigma_hname_chip_level_bottom'],
                #                                                          hname_cbc_top=self.fileinfo['common_noise_3sigma_hname_chip_level_top'],
                #                                                          cbc_level=True,
                #                                                          noise_type="common_3sigma")

                #     main_noise_dict[module_tag].update(common_3sigma_noise_dict)


            if self.testinfo.get("check_pedestal") == True:
                pede_dict = self.__prepare_pede_data(root_ptr,
                                                     ibrd,
                                                     iopt,
                                                     hname_cbc=self.fileinfo['pede_hname_chip_level'])
                main_noise_dict[module_tag].update(pede_dict)
            else:
                logger.info("skip checking pedestal info")


            if self.testinfo.get("check_extra") == True:
                extra_dict = self.__get_extra_info(root_ptr,
                                                   ibrd,
                                                   iopt)
                main_noise_dict[module_tag].update(extra_dict)
            else:
                logger.info("skip checking extra info, like S-Curve, LightYieldScans, BERT etc.")


        return main_noise_dict


        

    def getData(self):
        """
          Read the dictionary contains file names and other conditions required for plotting
          
        """
        main_noise_dict = {}
        
        nboards        = self.fileinfo["n_boards"]
        OGlist         = self.fileinfo["opticalgroups"]
        root_file_info = self.fileinfo["files"]

        if self.in_kira & self.in_ladder:
            raise RuntimeError("single_module_box & ladder: Both can not be yes")
        
        
        if self.in_ladder:
            module_info    = self.fileinfo["moduleinfo"]
            main_noise_dict = self.__get_data_for_ladder(nboards,
                                                         OGlist,
                                                         root_file_info,
                                                         module_info)
        elif self.in_kira:
            main_noise_dict = self.__get_data_for_kira(nboards,
                                                       OGlist,
                                                       root_file_info)
        
        else:
            raise RuntimeError("At least one of the single_module_box & ladder must be True")


        return main_noise_dict
