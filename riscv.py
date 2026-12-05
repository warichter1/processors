#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 21:03:51 2026

@author: wrichter
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd

pd.options.mode.chained_assignment = None


class RiscvCores:
    def __init__(self, url='https://www.riscvschool.com/risc-v-ip-cores/'):
        self.url = url
        self.soup = None
        self.baseUrls = None
        self.getPageUrls()
        self.coreDf = None
        self.errors = []

    def filterUrls(self,label):
        # print(label)
        if label == 'https://www.riscvschool.com/' or '<span' in label or 'author' in label:
            return False
        filterList = ['T-HEAD', 'Tiny', 'SiFive', 'RISC-V', 'RISCV', 'SSRV', 'Shakti', 'Syntacore', 'Efabless', 'Efabless',
                      'mmRISC','Microsemi', 'NOEL-V', 'GreenWaves', 'OpenHW', 'Semidynamics', 'OpenPiton', 'PULPino',
                      'NutShell', 'Steel core', 'WARP-V', 'DarkRISCV', 'Hummingbirdv2', 'Lizard', 'Western Digital',
                      'Rocket', 'Bluespec', 'XiangShan']
        for key in filterList:
            if key.lower() in label.lower():
                return True
        return False

    def getBsUrl(self, url):
        reqs = requests.get(url)
        self.soup = BeautifulSoup(reqs.text, 'html.parser')

    def getPageUrls(self):
        self.getBsUrl(self.url)
        urls = {}
        for link in self.soup.find_all('a'):
            pagelink = link.get('href')
            if pagelink is not None and 'https' in pagelink and self.filterUrls(str(link.contents[0]).strip()):
                # print(pagelink, link.contents[0])
                urls[pagelink] = link.contents[0]
        self.baseUrls = urls

    def processCoreInfo(self):
        coreInfo = {}
        for url in self.baseUrls.keys():
            try:
                df = self.getCoreInfo(url)
                if df is None:
                    continue
                print(f'Processing: {self.baseUrls[url]}')
                if self.coreDf is None:
                    self.coreDf = df
                else:
                    self.coreDf = pd.concat([self.coreDf, df], join='outer', ignore_index=True)
            except Exception as e:
                self.errors.append((url, e))
                # print(f'Error processing {url}: {e}')

    def getCoreInfo(self, url):
        """Parse RISC-V core information from a URL. Fields must be transposed."""
        description = self.baseUrls[url]
        result = pd.read_html(url)
        df = result[0]
        if len(result) > 1:
            df = df.drop(index=0).transpose()
            for i in range(1, len(result)):
                df = pd.concat([df, result[i].transpose()], ignore_index=True)
        df['description'] = description
        print(description)
        return df


if __name__ == '__main__':
    riscv = RiscvCores()
    riscv.processCoreInfo()
